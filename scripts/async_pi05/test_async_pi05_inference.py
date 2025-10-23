import asyncio
import logging
import time
import numpy as np
import cv2
from typing import Dict, Any, Optional, List
import argparse
from pathlib import Path
import json

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AsyncPi05Tester:
    """异步 Pi0.5 推理测试器"""
    
    def __init__(self, 
                 host: str = "localhost", 
                 port: int = 8765,
                 test_mode: str = "random"):
        self.host = host
        self.port = port
        self.test_mode = test_mode
        self.client = None
        
    async def connect(self):
        """连接到推理服务器"""
        try:
            from async_pi05_client import AsyncPi05Client
            self.client = AsyncPi05Client(host=self.host, port=self.port)
            await self.client.connect()
            logger.info("已连接到推理服务器")
            return True
        except Exception as e:
            logger.error(f"连接失败: {e}")
            return False
    
    async def disconnect(self):
        """断开连接"""
        if self.client:
            await self.client.disconnect()
            self.client = None
    
    def create_random_images(self, num_images: int = 3) -> Dict[str, np.ndarray]:
        """创建随机图像用于测试"""
        images = {}
        image_types = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
        
        for i, img_type in enumerate(image_types[:num_images]):
            # 创建随机图像
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            images[img_type] = img
            logger.info(f"创建随机图像: {img_type}, 形状: {img.shape}")
        
        return images
    
    def load_lerobot_images(self, episode_data: Dict[str, Any], frame_idx: int = 0) -> Dict[str, np.ndarray]:
        """从 LeRobot 数据加载图像"""
        images = {}
        
        try:
            # 尝试加载不同视角的图像
            image_keys = ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
            lerobot_keys = ["base", "left_wrist", "right_wrist"]  # LeRobot 数据中的键名
            
            for img_type, lerobot_key in zip(image_keys, lerobot_keys):
                if lerobot_key in episode_data:
                    img_data = episode_data[lerobot_key]
                    if isinstance(img_data, np.ndarray):
                        if len(img_data.shape) == 4:  # (T, H, W, C)
                            img = img_data[frame_idx]
                        elif len(img_data.shape) == 3:  # (H, W, C)
                            img = img_data
                        else:
                            logger.warning(f"不支持的图像形状: {img_data.shape}")
                            img = self.create_random_images(1)[img_type]
                    else:
                        logger.warning(f"图像数据类型不支持: {type(img_data)}")
                        img = self.create_random_images(1)[img_type]
                    
                    # 确保图像是 uint8 格式
                    if img.dtype != np.uint8:
                        img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                    
                    images[img_type] = img
                    logger.info(f"加载 LeRobot 图像: {img_type}, 形状: {img.shape}")
                else:
                    # 如果 LeRobot 数据中没有对应图像，使用随机图像
                    img = self.create_random_images(1)[img_type]
                    images[img_type] = img
                    logger.warning(f"LeRobot 数据中缺少 {lerobot_key}，使用随机图像")
        
        except Exception as e:
            logger.error(f"加载 LeRobot 图像失败: {e}")
            images = self.create_random_images()
        
        return images
    
    def create_fake_lerobot_episode(self) -> Dict[str, Any]:
        """创建模拟的 LeRobot 数据"""
        return {
            "base": np.random.randint(0, 255, (10, 224, 224, 3), dtype=np.uint8),
            "left_wrist": np.random.randint(0, 255, (10, 224, 224, 3), dtype=np.uint8),
            "right_wrist": np.random.randint(0, 255, (10, 224, 224, 3), dtype=np.uint8),
            "state": np.random.randn(10, 32).astype(np.float32),
            "actions": np.random.randn(10, 50, 32).astype(np.float32),
            "high_level_prompt": "Pick up the red block and place it in the box",
            "low_level_prompt": "Move to the red block, grasp it, lift it up, move to the box, place it down"
        }
    
    async def test_single_inference(self, 
                                  high_level_prompt: str,
                                  low_level_prompt: str = "ABCDEFG",
                                  use_lerobot: bool = False,
                                  episode_data: Optional[Dict] = None) -> Dict[str, Any]:
        """测试单个推理请求"""
        if not self.client:
            raise RuntimeError("未连接到服务器")
        
        # 准备图像数据
        if use_lerobot and episode_data:
            images = self.load_lerobot_images(episode_data)
        else:
            images = self.create_random_images()
        
        # 准备状态数据
        state = np.random.randn(32).astype(np.float32) if not use_lerobot else episode_data.get("state", np.random.randn(32).astype(np.float32))
        
        logger.info(f"开始推理测试:")
        logger.info(f"  高级任务: {high_level_prompt}")
        logger.info(f"  低级任务: {low_level_prompt}")
        logger.info(f"  使用 LeRobot 数据: {use_lerobot}")
        
        # 执行推理
        start_time = time.time()
        result = await self.client.infer(
            images=images,
            high_level_prompt=high_level_prompt,
            low_level_prompt=low_level_prompt,
            state=state,
            generate_subtask=True,
            max_decoding_steps=25,
            temperature=0.1
        )
        inference_time = time.time() - start_time
        
        # 打印结果
        logger.info("推理结果:")
        logger.info(f"  状态: {result.get('status')}")
        logger.info(f"  动作形状: {np.array(result['actions']).shape}")
        logger.info(f"  生成的子任务: {result.get('subtask')}")
        logger.info(f"  推理耗时: {inference_time:.3f}s")
        logger.info(f"  服务器时序: {result.get('timing', {})}")
        
        return result
    
    async def test_periodic_refresh(self, 
                                  high_level_prompt: str,
                                  low_level_prompt: str = "ABCDEFG",
                                  refresh_interval: float = 2.0,
                                  test_duration: float = 10.0) -> List[Dict[str, Any]]:
        """测试定期刷新功能"""
        if not self.client:
            raise RuntimeError("未连接到服务器")
        
        logger.info(f"开始定期刷新测试 (间隔: {refresh_interval}s, 持续时间: {test_duration}s)")
        
        # 准备图像数据
        images = self.create_random_images()
        state = np.random.randn(32).astype(np.float32)
        
        # 定义刷新回调
        refresh_results = []
        
        async def on_refresh(data):
            refresh_results.append(data)
            logger.info(f"🔄 收到子任务刷新 (第{data['refresh_count']}次):")
            logger.info(f"   新子任务: {data['subtask']}")
            logger.info(f"   时间戳: {data['timestamp']}")
        
        # 启动监听任务
        listen_task = asyncio.create_task(
            self.client.listen_for_refresh_messages(callback=on_refresh)
        )
        
        # 执行推理并启用定期刷新
        result = await self.client.infer(
            images=images,
            high_level_prompt=high_level_prompt,
            low_level_prompt=low_level_prompt,
            state=state,
            generate_subtask=True,
            subtask_refresh_interval=refresh_interval
        )
        
        logger.info("初始推理结果:")
        logger.info(f"  生成的子任务: {result.get('subtask')}")
        logger.info(f"  定期刷新已启用: {result.get('subtask_refresh_enabled')}")
        logger.info(f"  刷新间隔: {result.get('subtask_refresh_interval')}秒")
        
        # 等待刷新
        try:
            await asyncio.wait_for(listen_task, timeout=test_duration)
        except asyncio.TimeoutError:
            logger.info(f"测试完成，已观察 {test_duration} 秒的刷新过程")
        finally:
            listen_task.cancel()
        
        logger.info(f"总共收到 {len(refresh_results)} 次刷新")
        return refresh_results
    
    async def test_batch_inference(self, 
                                  test_cases: List[Dict[str, str]],
                                  delay_between_requests: float = 0.5) -> List[Dict[str, Any]]:
        """测试批量推理"""
        if not self.client:
            raise RuntimeError("未连接到服务器")
        
        logger.info(f"开始批量推理测试，共 {len(test_cases)} 个请求")
        
        results = []
        for i, test_case in enumerate(test_cases):
            logger.info(f"处理请求 {i+1}/{len(test_cases)}: {test_case['high_level_prompt']}")
            
            try:
                # 准备图像数据
                images = self.create_random_images()
                state = np.random.randn(32).astype(np.float32)
                
                result = await self.client.infer(
                    images=images,
                    high_level_prompt=test_case['high_level_prompt'],
                    low_level_prompt=test_case.get('low_level_prompt', 'ABCDEFG'),
                    state=state,
                    generate_subtask=True
                )
                
                results.append(result)
                logger.info(f"  请求 {i+1} 成功，子任务: {result.get('subtask')}")
                
                if i < len(test_cases) - 1:
                    await asyncio.sleep(delay_between_requests)
                    
            except Exception as e:
                logger.error(f"请求 {i+1} 失败: {e}")
                results.append({"error": str(e)})
        
        return results
    
    async def run_comprehensive_test(self):
        """运行综合测试"""
        logger.info("=" * 60)
        logger.info("开始 Pi0.5 异步推理综合测试")
        logger.info("=" * 60)
        
        # 测试用例
        test_cases = [
            {
                "high_level_prompt": "Pick up the red block and place it in the box",
                "low_level_prompt": "Move to the red block, grasp it, lift it up, move to the box, place it down"
            },
            {
                "high_level_prompt": "Open the drawer and take out the pen",
                "low_level_prompt": "Reach for the drawer handle, pull it open, locate the pen, grasp it, remove it"
            },
            {
                "high_level_prompt": "Clean the table surface",
                "low_level_prompt": "Locate cleaning supplies, pick up cloth, wipe table in circular motions"
            }
        ]
        
        try:
            # 1. 测试单个推理
            logger.info("\n1. 测试单个推理请求")
            result = await self.test_single_inference(
                high_level_prompt="Pick up the flashcard on the table",
                low_level_prompt="Move to the table, locate the flashcard, grasp it, lift it up"
            )
            
            # 2. 测试定期刷新
            logger.info("\n2. 测试定期刷新功能")
            refresh_results = await self.test_periodic_refresh(
                high_level_prompt="Organize the workspace",
                low_level_prompt="Sort items by category, arrange neatly",
                refresh_interval=2.0,
                test_duration=8.0
            )
            
            # 3. 测试批量推理
            logger.info("\n3. 测试批量推理")
            batch_results = await self.test_batch_inference(test_cases)
            
            # 4. 测试 LeRobot 数据
            logger.info("\n4. 测试 LeRobot 数据")
            fake_episode = self.create_fake_lerobot_episode()
            lerobot_result = await self.test_single_inference(
                high_level_prompt="Complete the manipulation task",
                low_level_prompt="Execute the planned sequence",
                use_lerobot=True,
                episode_data=fake_episode
            )
            
            # 总结结果
            logger.info("\n" + "=" * 60)
            logger.info("测试总结:")
            logger.info(f"  单个推理: {'成功' if result.get('status') == 'success' else '失败'}")
            logger.info(f"  定期刷新: 收到 {len(refresh_results)} 次刷新")
            logger.info(f"  批量推理: {len([r for r in batch_results if 'error' not in r])}/{len(batch_results)} 成功")
            logger.info(f"  LeRobot 数据: {'成功' if lerobot_result.get('status') == 'success' else '失败'}")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"测试过程中出错: {e}")
            raise


async def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Pi0.5 异步推理测试")
    parser.add_argument("--host", default="localhost", help="服务器地址")
    parser.add_argument("--port", type=int, default=8765, help="服务器端口")
    parser.add_argument("--test-mode", choices=["single", "periodic", "batch", "comprehensive"], 
                       default="comprehensive", help="测试模式")
    parser.add_argument("--high-prompt", default="Pick up the red block", help="高级任务描述")
    parser.add_argument("--low-prompt", default="Move to block, grasp it, lift up", help="低级任务描述")
    parser.add_argument("--refresh-interval", type=float, default=2.0, help="刷新间隔（秒）")
    parser.add_argument("--test-duration", type=float, default=10.0, help="测试持续时间（秒）")
    
    args = parser.parse_args()
    
    # 创建测试器
    tester = AsyncPi05Tester(host=args.host, port=args.port)
    
    try:
        # 连接到服务器
        if not await tester.connect():
            logger.error("无法连接到服务器，请确保服务器正在运行")
            return
        
        # 根据测试模式运行测试
        if args.test_mode == "single":
            await tester.test_single_inference(
                high_level_prompt=args.high_prompt,
                low_level_prompt=args.low_prompt
            )
        elif args.test_mode == "periodic":
            await tester.test_periodic_refresh(
                high_level_prompt=args.high_prompt,
                low_level_prompt=args.low_prompt,
                refresh_interval=args.refresh_interval,
                test_duration=args.test_duration
            )
        elif args.test_mode == "batch":
            test_cases = [
                {"high_level_prompt": "Task 1", "low_level_prompt": "Subtask 1"},
                {"high_level_prompt": "Task 2", "low_level_prompt": "Subtask 2"},
                {"high_level_prompt": "Task 3", "low_level_prompt": "Subtask 3"},
            ]
            await tester.test_batch_inference(test_cases)
        else:  # comprehensive
            await tester.run_comprehensive_test()
    
    except KeyboardInterrupt:
        logger.info("用户中断测试")
    except Exception as e:
        logger.error(f"测试失败: {e}")
    finally:
        await tester.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
