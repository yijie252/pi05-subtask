#!/usr/bin/env python3
"""
快速测试 Pi0.5 异步推理脚本
支持随机图像和 LeRobot 数据输入
"""

import asyncio
import logging
import time
import numpy as np
import cv2
from typing import Dict, Any, Optional
import argparse

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class QuickPi05Tester:
    """快速 Pi0.5 测试器"""
    
    def __init__(self, host: str = "localhost", port: int = 8765):
        self.host = host
        self.port = port
        self.client = None
    
    async def connect(self):
        """连接到服务器"""
        try:
            from async_pi05_client import AsyncPi05Client
            self.client = AsyncPi05Client(host=self.host, port=self.port)
            await self.client.connect()
            logger.info("✅ 已连接到推理服务器")
            return True
        except Exception as e:
            logger.error(f"❌ 连接失败: {e}")
            return False
    
    async def disconnect(self):
        """断开连接"""
        if self.client:
            await self.client.disconnect()
            self.client = None
    
    def create_test_images(self, use_real_images: bool = False) -> Dict[str, np.ndarray]:
        """创建测试图像"""
        images = {}
        
        if use_real_images:
            # 尝试加载真实图像
            image_paths = {
                "base_0_rgb": "faceImg.png",
                "left_wrist_0_rgb": "leftImg.png", 
                "right_wrist_0_rgb": "rightImg.png"
            }
            
            for key, path in image_paths.items():
                try:
                    img = cv2.imread(path)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        images[key] = img
                        logger.info(f"📷 加载真实图像: {key} ({img.shape})")
                    else:
                        raise FileNotFoundError(f"图像文件不存在: {path}")
                except Exception as e:
                    logger.warning(f"⚠️ 无法加载 {path}: {e}，使用随机图像")
                    images[key] = self._create_random_image()
        else:
            # 创建随机图像
            for key in ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]:
                images[key] = self._create_random_image()
                logger.info(f"🎲 创建随机图像: {key}")
        
        return images
    
    def _create_random_image(self, height: int = 224, width: int = 224) -> np.ndarray:
        """创建随机图像"""
        return np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    
    async def test_basic_inference(self, 
                                 high_prompt: str,
                                 low_prompt: str = "ABCDEFG",
                                 use_real_images: bool = False) -> Dict[str, Any]:
        """测试基础推理"""
        logger.info("🚀 开始基础推理测试")
        logger.info(f"   高级任务: {high_prompt}")
        logger.info(f"   低级任务: {low_prompt}")
        logger.info(f"   使用真实图像: {use_real_images}")
        
        # 准备数据
        images = self.create_test_images(use_real_images)
        state = np.random.randn(32).astype(np.float32)
        
        # 执行推理
        start_time = time.time()
        result = await self.client.infer(
            images=images,
            high_level_prompt=high_prompt,
            low_level_prompt=low_prompt,
            state=state,
            generate_subtask=True,
            max_decoding_steps=25,
            temperature=0.1
        )
        inference_time = time.time() - start_time
        
        # 显示结果
        logger.info("📊 推理结果:")
        logger.info(f"   状态: {result.get('status')}")
        logger.info(f"   动作形状: {np.array(result['actions']).shape}")
        logger.info(f"   生成的子任务: {result.get('subtask')}")
        logger.info(f"   推理耗时: {inference_time:.3f}s")
        
        if result.get('timing'):
            timing = result['timing']
            logger.info(f"   服务器时序: 总耗时={timing.get('total_ms', 0):.1f}ms, "
                       f"动作={timing.get('action_ms', 0):.1f}ms, "
                       f"子任务={timing.get('subtask_ms', 0):.1f}ms")
        
        return result
    
    async def test_periodic_refresh(self, 
                                  high_prompt: str,
                                  low_prompt: str = "ABCDEFG",
                                  refresh_interval: float = 2.0,
                                  test_duration: float = 8.0) -> int:
        """测试定期刷新"""
        logger.info("🔄 开始定期刷新测试")
        logger.info(f"   刷新间隔: {refresh_interval}s")
        logger.info(f"   测试时长: {test_duration}s")
        
        # 准备数据
        images = self.create_test_images()
        state = np.random.randn(32).astype(np.float32)
        
        # 刷新回调
        refresh_count = 0
        
        async def on_refresh(data):
            nonlocal refresh_count
            refresh_count += 1
            logger.info(f"🔄 刷新 #{data['refresh_count']}: {data['subtask']}")
        
        # 启动监听
        listen_task = asyncio.create_task(
            self.client.listen_for_refresh_messages(callback=on_refresh)
        )
        
        # 执行推理并启用刷新
        result = await self.client.infer(
            images=images,
            high_level_prompt=high_prompt,
            low_level_prompt=low_prompt,
            state=state,
            generate_subtask=True,
            subtask_refresh_interval=refresh_interval
        )
        
        logger.info(f"✅ 初始子任务: {result.get('subtask')}")
        logger.info(f"✅ 定期刷新已启用: {result.get('subtask_refresh_enabled')}")
        
        # 等待刷新
        try:
            await asyncio.wait_for(listen_task, timeout=test_duration)
        except asyncio.TimeoutError:
            logger.info(f"⏰ 测试完成，观察了 {test_duration}s")
        finally:
            listen_task.cancel()
        
        logger.info(f"📈 总共收到 {refresh_count} 次刷新")
        return refresh_count
    
    async def test_batch_requests(self, test_prompts: list) -> Dict[str, Any]:
        """测试批量请求"""
        logger.info(f"📦 开始批量测试，共 {len(test_prompts)} 个请求")
        
        results = []
        success_count = 0
        
        for i, prompt in enumerate(test_prompts):
            logger.info(f"   处理请求 {i+1}/{len(test_prompts)}: {prompt}")
            
            try:
                images = self.create_test_images()
                state = np.random.randn(32).astype(np.float32)
                
                result = await self.client.infer(
                    images=images,
                    high_level_prompt=prompt,
                    low_level_prompt="ABCDEFG",
                    state=state,
                    generate_subtask=True
                )
                
                results.append(result)
                if result.get('status') == 'success':
                    success_count += 1
                    logger.info(f"   ✅ 成功: {result.get('subtask')}")
                else:
                    logger.warning(f"   ⚠️ 失败: {result.get('status')}")
                
                # 请求间延迟
                if i < len(test_prompts) - 1:
                    await asyncio.sleep(0.5)
                    
            except Exception as e:
                logger.error(f"   ❌ 错误: {e}")
                results.append({"error": str(e)})
        
        logger.info(f"📊 批量测试完成: {success_count}/{len(test_prompts)} 成功")
        return {"results": results, "success_count": success_count, "total": len(test_prompts)}


async def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="快速 Pi0.5 推理测试")
    parser.add_argument("--host", default="localhost", help="服务器地址")
    parser.add_argument("--port", type=int, default=8765, help="服务器端口")
    parser.add_argument("--mode", choices=["basic", "refresh", "batch", "all"], 
                       default="all", help="测试模式")
    parser.add_argument("--high-prompt", default="Pick up the red block", help="高级任务")
    parser.add_argument("--low-prompt", default="Move to block, grasp it", help="低级任务")
    parser.add_argument("--real-images", action="store_true", help="使用真实图像")
    parser.add_argument("--refresh-interval", type=float, default=2.0, help="刷新间隔")
    parser.add_argument("--test-duration", type=float, default=6.0, help="测试时长")
    
    args = parser.parse_args()
    
    # 创建测试器
    tester = QuickPi05Tester(host=args.host, port=args.port)
    
    try:
        # 连接服务器
        if not await tester.connect():
            logger.error("❌ 无法连接到服务器，请确保服务器正在运行")
            logger.info("💡 启动服务器: python async_pi05_websocket_server.py")
            return
        
        logger.info("🎯 开始 Pi0.5 快速测试")
        logger.info("=" * 50)
        
        # 根据模式运行测试
        if args.mode in ["basic", "all"]:
            logger.info("\n1️⃣ 基础推理测试")
            await tester.test_basic_inference(
                high_prompt=args.high_prompt,
                low_prompt=args.low_prompt,
                use_real_images=args.real_images
            )
        
        if args.mode in ["refresh", "all"]:
            logger.info("\n2️⃣ 定期刷新测试")
            refresh_count = await tester.test_periodic_refresh(
                high_prompt=args.high_prompt,
                low_prompt=args.low_prompt,
                refresh_interval=args.refresh_interval,
                test_duration=args.test_duration
            )
        
        if args.mode in ["batch", "all"]:
            logger.info("\n3️⃣ 批量请求测试")
            test_prompts = [
                "Pick up the red block",
                "Open the drawer",
                "Clean the table",
                "Organize the workspace",
                "Close the door"
            ]
            batch_result = await tester.test_batch_requests(test_prompts)
        
        logger.info("\n🎉 所有测试完成！")
        
    except KeyboardInterrupt:
        logger.info("\n⏹️ 用户中断测试")
    except Exception as e:
        logger.error(f"\n❌ 测试失败: {e}")
    finally:
        await tester.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
