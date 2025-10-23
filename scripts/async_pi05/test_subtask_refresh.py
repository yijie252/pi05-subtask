#!/usr/bin/env python3
"""
测试 Pi0.5 子任务刷新功能
验证生成 subtask 后如何更新 low_level_prompt
"""

import asyncio
import logging
import time
import numpy as np
from typing import Dict, Any, List

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SubtaskRefreshTester:
    """子任务刷新测试器"""
    
    def __init__(self, host: str = "localhost", port: int = 8765):
        self.host = host
        self.port = port
        self.client = None
        self.refresh_history = []
    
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
    
    def create_test_images(self) -> Dict[str, np.ndarray]:
        """创建测试图像"""
        images = {}
        for key in ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]:
            images[key] = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        return images
    
    async def test_subtask_refresh_cycle(self, 
                                       high_level_prompt: str,
                                       initial_low_prompt: str = "ABCDEFG",
                                       refresh_interval: float = 3.0,
                                       test_duration: float = 15.0) -> List[Dict[str, Any]]:
        """测试子任务刷新循环"""
        logger.info("🔄 开始子任务刷新循环测试")
        logger.info(f"   高级任务: {high_level_prompt}")
        logger.info(f"   初始低级任务: {initial_low_prompt}")
        logger.info(f"   刷新间隔: {refresh_interval}s")
        logger.info(f"   测试时长: {test_duration}s")
        
        # 准备数据
        images = self.create_test_images()
        state = np.random.randn(32).astype(np.float32)
        
        # 刷新历史记录
        refresh_history = []
        current_low_prompt = initial_low_prompt
        
        async def on_refresh(data):
            nonlocal current_low_prompt
            refresh_history.append({
                "refresh_count": data['refresh_count'],
                "new_subtask": data['subtask'],
                "timestamp": data['timestamp'],
                "previous_low_prompt": current_low_prompt
            })
            current_low_prompt = data['subtask']  # 更新当前的低级任务
            logger.info(f"🔄 刷新 #{data['refresh_count']}: {data['subtask']}")
            logger.info(f"   前一个低级任务: {refresh_history[-1]['previous_low_prompt']}")
        
        # 启动监听
        listen_task = asyncio.create_task(
            self.client.listen_for_refresh_messages(callback=on_refresh)
        )
        
        # 执行初始推理
        logger.info("🚀 执行初始推理...")
        result = await self.client.infer(
            images=images,
            high_level_prompt=high_level_prompt,
            low_level_prompt=initial_low_prompt,
            state=state,
            generate_subtask=True,
            subtask_refresh_interval=refresh_interval
        )
        
        logger.info(f"✅ 初始推理完成:")
        logger.info(f"   初始子任务: {result.get('subtask')}")
        logger.info(f"   定期刷新已启用: {result.get('subtask_refresh_enabled')}")
        
        # 等待刷新
        try:
            await asyncio.wait_for(listen_task, timeout=test_duration)
        except asyncio.TimeoutError:
            logger.info(f"⏰ 测试完成，观察了 {test_duration}s")
        finally:
            listen_task.cancel()
        
        # 分析刷新历史
        logger.info(f"📊 刷新历史分析:")
        logger.info(f"   总刷新次数: {len(refresh_history)}")
        
        for i, refresh in enumerate(refresh_history):
            logger.info(f"   刷新 #{refresh['refresh_count']}:")
            logger.info(f"     前一个: {refresh['previous_low_prompt']}")
            logger.info(f"     新子任务: {refresh['new_subtask']}")
            logger.info(f"     时间: {refresh['timestamp']}")
        
        return refresh_history
    
    async def test_subtask_evolution(self, 
                                   high_level_prompt: str,
                                   num_cycles: int = 5) -> List[Dict[str, Any]]:
        """测试子任务演化过程"""
        logger.info(f"🧬 开始子任务演化测试，共 {num_cycles} 个周期")
        
        evolution_history = []
        current_low_prompt = "ABCDEFG"
        
        for cycle in range(num_cycles):
            logger.info(f"\n--- 周期 {cycle + 1}/{num_cycles} ---")
            logger.info(f"当前低级任务: {current_low_prompt}")
            
            # 准备数据
            images = self.create_test_images()
            state = np.random.randn(32).astype(np.float32)
            
            # 执行推理
            result = await self.client.infer(
                images=images,
                high_level_prompt=high_level_prompt,
                low_level_prompt=current_low_prompt,
                state=state,
                generate_subtask=True
            )
            
            new_subtask = result.get('subtask', '')
            logger.info(f"生成的新子任务: {new_subtask}")
            
            # 记录演化历史
            evolution_history.append({
                "cycle": cycle + 1,
                "input_low_prompt": current_low_prompt,
                "generated_subtask": new_subtask,
                "actions_shape": np.array(result['actions']).shape
            })
            
            # 更新低级任务为新的子任务
            current_low_prompt = new_subtask
            logger.info(f"更新低级任务: {current_low_prompt}")
            
            # 周期间延迟
            if cycle < num_cycles - 1:
                await asyncio.sleep(1.0)
        
        # 分析演化过程
        logger.info(f"\n📈 演化过程分析:")
        for evolution in evolution_history:
            logger.info(f"   周期 {evolution['cycle']}:")
            logger.info(f"     输入: {evolution['input_low_prompt']}")
            logger.info(f"     输出: {evolution['generated_subtask']}")
            logger.info(f"     动作形状: {evolution['actions_shape']}")
        
        return evolution_history
    
    async def test_subtask_consistency(self, 
                                     high_level_prompt: str,
                                     low_prompt: str = "ABCDEFG",
                                     num_tests: int = 3) -> Dict[str, Any]:
        """测试子任务一致性"""
        logger.info(f"🎯 开始子任务一致性测试，共 {num_tests} 次")
        
        results = []
        
        for test in range(num_tests):
            logger.info(f"\n--- 测试 {test + 1}/{num_tests} ---")
            
            # 准备数据
            images = self.create_test_images()
            state = np.random.randn(32).astype(np.float32)
            
            # 执行推理
            result = await self.client.infer(
                images=images,
                high_level_prompt=high_level_prompt,
                low_level_prompt=low_prompt,
                state=state,
                generate_subtask=True
            )
            
            results.append({
                "test": test + 1,
                "subtask": result.get('subtask', ''),
                "actions_shape": np.array(result['actions']).shape,
                "timing": result.get('timing', {})
            })
            
            logger.info(f"   子任务: {result.get('subtask')}")
            logger.info(f"   动作形状: {np.array(result['actions']).shape}")
            
            if test < num_tests - 1:
                await asyncio.sleep(0.5)
        
        # 分析一致性
        subtasks = [r['subtask'] for r in results]
        unique_subtasks = set(subtasks)
        
        logger.info(f"\n📊 一致性分析:")
        logger.info(f"   总测试次数: {num_tests}")
        logger.info(f"   唯一子任务数: {len(unique_subtasks)}")
        logger.info(f"   一致性: {len(unique_subtasks) == 1}")
        
        for i, result in enumerate(results):
            logger.info(f"   测试 {i+1}: {result['subtask']}")
        
        return {
            "results": results,
            "unique_subtasks": list(unique_subtasks),
            "consistency": len(unique_subtasks) == 1
        }


async def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Pi0.5 子任务刷新测试")
    parser.add_argument("--host", default="localhost", help="服务器地址")
    parser.add_argument("--port", type=int, default=8765, help="服务器端口")
    parser.add_argument("--test-mode", choices=["refresh", "evolution", "consistency", "all"], 
                       default="all", help="测试模式")
    parser.add_argument("--high-prompt", default="Pick up the red block and organize the workspace", 
                       help="高级任务")
    parser.add_argument("--low-prompt", default="Move to the block, grasp it", help="初始低级任务")
    parser.add_argument("--refresh-interval", type=float, default=3.0, help="刷新间隔")
    parser.add_argument("--test-duration", type=float, default=15.0, help="测试时长")
    parser.add_argument("--num-cycles", type=int, default=5, help="演化周期数")
    parser.add_argument("--num-tests", type=int, default=3, help="一致性测试次数")
    
    args = parser.parse_args()
    
    # 创建测试器
    tester = SubtaskRefreshTester(host=args.host, port=args.port)
    
    try:
        # 连接服务器
        if not await tester.connect():
            logger.error("❌ 无法连接到服务器")
            return
        
        logger.info("🎯 开始 Pi0.5 子任务刷新测试")
        logger.info("=" * 60)
        
        # 根据模式运行测试
        if args.test_mode in ["refresh", "all"]:
            logger.info("\n1️⃣ 子任务刷新循环测试")
            refresh_history = await tester.test_subtask_refresh_cycle(
                high_level_prompt=args.high_prompt,
                initial_low_prompt=args.low_prompt,
                refresh_interval=args.refresh_interval,
                test_duration=args.test_duration
            )
        
        if args.test_mode in ["evolution", "all"]:
            logger.info("\n2️⃣ 子任务演化测试")
            evolution_history = await tester.test_subtask_evolution(
                high_level_prompt=args.high_prompt,
                num_cycles=args.num_cycles
            )
        
        if args.test_mode in ["consistency", "all"]:
            logger.info("\n3️⃣ 子任务一致性测试")
            consistency_result = await tester.test_subtask_consistency(
                high_level_prompt=args.high_prompt,
                low_prompt=args.low_prompt,
                num_tests=args.num_tests
            )
        
        logger.info("\n🎉 所有测试完成！")
        
    except KeyboardInterrupt:
        logger.info("\n⏹️ 用户中断测试")
    except Exception as e:
        logger.error(f"\n❌ 测试失败: {e}")
    finally:
        await tester.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
