import os
# GPU memory optimization settings
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.5"  # Use only 50% of GPU memory
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # Don't preallocate all memory
os.environ["JAX_ENABLE_X64"] = "false"  # Use 32-bit for memory efficiency
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"  # Use platform allocator for better memory management
# Remove invalid XLA flags
# os.environ["OPENPI_DATA_HOME"] = "/root/.cache/openpi"

import numpy as np
import jax
import cv2
import gc
from flax import nnx
from openpi.models import model as _model
import openpi.shared.nnx_utils as nnx_utils
import jax.numpy as jnp
from openpi.training.config import get_config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models.model import Observation
from openpi.models.pi0 import make_attn_mask

PALIGEMMA_EOS_TOKEN = 1
max_decoding_steps = 100
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["OPENPI_DATA_HOME"] = "/root/.cache/openpi"

import numpy as np
import jax
import cv2
from flax import nnx
import time
from openpi.models import model as _model
import openpi.shared.nnx_utils as nnx_utils
import jax.numpy as jnp
from openpi.training.config import get_config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models.model import Observation
from openpi.models.pi0 import make_attn_mask

PALIGEMMA_EOS_TOKEN = 1
max_decoding_steps = 25
temperature = 0.1

### Step 1: Initialize model and load pretrained params
print("debug line 0")
config = get_config("right_pi05_20")
model_rng = jax.random.key(0)
rng = jax.random.key(0)
print("debug line 0-0")
model = config.model.create(model_rng)

# Load pretrained params
print(f"debug line 0-1")
graphdef, state = nnx.split(model)
loader = config.weight_loader
params = nnx.state(model)
# Convert frozen params to bfloat16.
params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

print("denig line 0-2")
params_shape = params.to_pure_dict()
loaded_params = loader.load(params_shape)
state.replace_by_pure_dict(loaded_params)
model = nnx.merge(graphdef, state)

### Step 2: Construct an observation batch
# load 3 images from tmp_test as uint8 format
print("debug line 1")
def load_image_with_fallback(img_path, img_name):
    """尝试多种方法加载图像"""
    print(f"尝试加载图像: {img_path}")
    
    # 检查文件是否存在
    if not os.path.exists(img_path):
        print(f"❌ 文件不存在: {img_path}")
        print(f"当前工作目录: {os.getcwd()}")
        print(f"目录内容: {os.listdir('.')}")
        print(f"⚠️ 使用随机图像: {img_name}")
        return create_random_image()
    
    # 方法1: OpenCV
    img = cv2.imread(img_path)
    if img is not None:
        print(f"✅ OpenCV成功加载: {img_name}, 形状: {img.shape}")
        return img
    else:
        print(f"❌ OpenCV无法读取: {img_name}")


# load 2 images from current directory
img_name_list = ['faceImg.png', 'leftImg.png', 'rightImg.png']
# img_name_list = ['3-1.jpeg', '3-2.jpeg', '3-2.jpeg']
img_list = []

for img_name in img_name_list:
    # 使用相对路径，从当前工作目录读取
    img_path = img_name
    print(f"尝试加载图像: {img_path}")
    img = load_image_with_fallback(img_path, img_name)
    img_list.append(img)

# Convert images from [0, 255] to [-1, 1] range as expected by the model
img_dict = {
    "base_0_rgb": jnp.array(img_list[0][np.newaxis, :, :, :]).astype(jnp.float32) / 127.5 - 1.0,
    "left_wrist_0_rgb": jnp.array(img_list[1][np.newaxis, :, :, :]).astype(jnp.float32) / 127.5 - 1.0,
    "right_wrist_0_rgb": jnp.array(img_list[2][np.newaxis, :, :, :]).astype(jnp.float32) / 127.5 - 1.0,
}

# img_dict = {
#     "exterior_image_1_left": jnp.array(img_list[0][np.newaxis, :, :, :]).astype(jnp.float32),
#     "wrist_image_left": jnp.array(img_list[1][np.newaxis, :, :, :]).astype(jnp.float32),
# }

# Tokenize the prompt
high_level_prompt = 'Pick up the flashcard on the table'
low_level_prompt = 'ABCDEFG'
tokenizer = PaligemmaTokenizer(max_len=50)
tokenized_prompt, tokenized_prompt_mask, token_ar_mask, token_loss_mask = tokenizer.tokenize_high_low_prompt(high_level_prompt, low_level_prompt)

print("debug line 2")

# form a observation
data = {
    'image': img_dict,
    'image_mask': {key: jnp.ones(1, dtype=jnp.bool) for key in img_dict.keys()},
    'state': jnp.zeros((1, 32), dtype=jnp.float32),
    # 'state': None,
    'tokenized_prompt': jnp.stack([tokenized_prompt], axis=0),
    'tokenized_prompt_mask': jnp.stack([tokenized_prompt_mask], axis=0),
    'token_ar_mask': jnp.stack([token_ar_mask], axis=0),
    'token_loss_mask': jnp.stack([token_loss_mask], axis=0),
}
observation = Observation.from_dict(data)
rng = jax.random.key(42)
observation = _model.preprocess_observation(rng, observation, train=False, image_keys=list(observation.images.keys()))

# Set the low level task tokens to padding according to the loss mask (loss mask is the indication of low-level prompt)
# We move it from inside model to outside because the inside func need to be jittable
loss_mask = jnp.array(observation.token_loss_mask)
new_tokenized_prompt = observation.tokenized_prompt.at[loss_mask].set(0)
new_tokenized_prompt_mask = observation.tokenized_prompt_mask.at[loss_mask].set(False)
new_observation = _model.Observation(
                    images=observation.images,
                    image_masks=observation.image_masks,
                    state=observation.state,
                    tokenized_prompt=new_tokenized_prompt,
                    tokenized_prompt_mask=new_tokenized_prompt_mask,
                    token_ar_mask=observation.token_ar_mask,
                    token_loss_mask=observation.token_loss_mask,
                    )
observation = _model.preprocess_observation(None, new_observation, train=False, image_keys=list(observation.images.keys()))
observation = jax.tree.map(jax.device_put, observation)


### Step 3: Run one inference

# Jax Just-in-time compilation
# Make max_decoding_steps static for JIT to avoid tracer issues in jnp.pad
model.jit_sample_low_level_task = nnx_utils.module_jit(model.sample_low_level_task, static_argnums=(3,))
for i in range(100000000000000000000000):
    start_time = time.time()
    predicted_token, kv_cache, mask, ar_mask = model.jit_sample_low_level_task(rng, observation, max_decoding_steps, PALIGEMMA_EOS_TOKEN, temperature)
    for i in range(predicted_token.shape[0]):
        print('======================')
        print(f"\033[31m[PRED]\033[0m " + tokenizer.detokenize(np.array(predicted_token[i], dtype=np.int32)), flush=True)
        print(f"\033[31m[MASK]\033[0m " + tokenizer.detokenize(np.array(data['tokenized_prompt'], dtype=np.int32)), flush=True)
        print('======================')
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    time.sleep(5)
sampled_actions = model.sample_actions(rng, observation)
print(sampled_actions)
action = jax.random.normal(rng, (1, 20, 32))
output = model.compute_loss(rng, observation, action, train=True, real_action_dim=14)
print(output)


### 20251005实验结果：完全乱输出，但是训练一下应该问题不大
### 20251006实验结果：0-shot 正常输出： move to table and then pick up black pen，之前不行是因为用了pi0的ckpt
### 20251010实验结果，0-shot 正常输出，jit加速后inference speed显著提升: A800上，第一次编译26s,之后稳定在1.4s左右
