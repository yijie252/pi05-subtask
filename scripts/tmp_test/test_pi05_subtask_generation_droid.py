import os
from pkgutil import ImpImporter
# GPU memory optimization settings
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.8"  # Use only 50% of GPU memory
# os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # Don't preallocate all memory
# os.environ["JAX_ENABLE_X64"] = "false"  # Use 32-bit for memory efficiency
# os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"  # Use platform allocator for better memory management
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
max_decoding_steps = 200
temperature = 0.1

### Step 1: Initialize model and load pretrained params
# Use the original config for compatibility with pretrained weights
config = get_config("pi05_libero")
model_rng = jax.random.key(0)
rng = jax.random.key(0)
model = config.model.create(model_rng)

# Load pretrained params
graphdef, state = nnx.split(model)
loader = config.weight_loader
params = nnx.state(model)
# Convert frozen params to bfloat16.
params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

params_shape = params.to_pure_dict()
loaded_params = loader.load(params_shape)
state.replace_by_pure_dict(loaded_params)
model = nnx.merge(graphdef, state)
# Clear memory after model loading and set model to eval mode
gc.collect()
jax.clear_caches()
model.eval()  # Set to evaluation mode to reduce memory usage

### Step 2: Construct an observation batch
# 定义辅助函数
def create_random_image(height=224, width=224):
    """创建随机图像作为fallback"""
    return np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)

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
# img_dict = {
#     "base_0_rgb": jnp.array(img_list[0][np.newaxis, :, :, :]).astype(jnp.float32) / 127.5 - 1.0,
#     "left_wrist_0_rgb": jnp.array(img_list[1][np.newaxis, :, :, :]).astype(jnp.float32) / 127.5 - 1.0,
#     "right_wrist_0_rgb": jnp.array(img_list[2][np.newaxis, :, :, :]).astype(jnp.float32) / 127.5 - 1.0,
# }

img_dict = {
    "exterior_image_1_left": jnp.array(img_list[0][np.newaxis, :, :, :]).astype(jnp.float32),
    "wrist_image_left": jnp.array(img_list[1][np.newaxis, :, :, :]).astype(jnp.float32),
}
# Tokenize the prompt
high_level_prompt = 'pick up anything'
low_level_prompt = ''
tokenizer = PaligemmaTokenizer(max_len=200)
state = jnp.zeros((1, 8), dtype=jnp.float32)
tokenized_prompt, tokenized_prompt_mask, token_ar_mask, token_loss_mask = tokenizer.tokenize_high_low_prompt(high_level_prompt, low_level_prompt, state)

# form a observation
data = {
    'image': img_dict,
    'image_mask': {key: jnp.ones(1, dtype=jnp.bool) for key in img_dict.keys()},
    'state': jnp.array([  2.3815858, -35.23897  ,   7.553561 , 114.8252   ,   3.415656 , 46.074375 ,  -0.7259902, 0.00023451]).astype(jnp.float32)[np.newaxis, :],
    # 'state': jnp.zeros((1, 8), dtype=jnp.float32),
    'tokenized_prompt': jnp.stack([tokenized_prompt], axis=0),
    'tokenized_prompt_mask': jnp.stack([tokenized_prompt_mask], axis=0),
    'token_ar_mask': jnp.stack([token_ar_mask], axis=0),
    'token_loss_mask': jnp.stack([token_loss_mask], axis=0),
}
observation = Observation.from_dict(data)
rng = jax.random.key(42)
observation = _model.preprocess_observation(rng, observation, train=False, image_keys=list(observation.images.keys()))

### Step 3: Run one inference
# Clear memory before inference
gc.collect()
jax.clear_caches()

# Move to CPU for generation to avoid memory issues
# with jax.default_device(jax.devices('cpu')[0]):
import time
start_time = time.time()
for i in range(1000000000):
    output_tokens = model.sample_low_level_task(rng, observation, max_decoding_steps, PALIGEMMA_EOS_TOKEN, temperature, tokenizer)
    # actions = model.sample_actions(rng, observation, num_steps=10)
    # print(actions)
    # print(output_tokens)
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")

### 20251005实验结果：完全乱输出，但是训练一下应该问题不大
### 20251006实验结果：0-shot 正常输出： move to table and then pick up black pen，之前不行是因为用了pi0的ckpt