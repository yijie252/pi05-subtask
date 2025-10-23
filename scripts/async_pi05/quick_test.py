#!/usr/bin/env python3
"""
快速测试 Pi0.5 子任务刷新功能
"""

import asyncio
import logging
import numpy as np
from typing import Dict

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


async def quick_test():
    """快速测试子任务刷新功能"""
    client = None
    listen_task = None
    refresh_count = 0
    
    try:
        from async_pi05_client import AsyncPi05Client
        
        # 连接到服务器
        client = AsyncPi05Client(host="localhost", port=8765)
        await client.connect()
        logger.info("✅ 已连接到服务器")
        
        # 创建测试图像
        images = {
            "base_0_rgb": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
            "left_wrist_0_rgb": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
            "right_wrist_0_rgb": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        }
        
        # 刷新回调
        async def on_refresh(data):
            nonlocal refresh_count
            refresh_count += 1
            logger.info(f"🔄 刷新 #{data['refresh_count']}: {data['subtask']}")
        
        # 启动监听
        listen_task = asyncio.create_task(
            client.listen_for_refresh_messages(callback=on_refresh)
        )
        
        # 执行推理并启用定期刷新
        logger.info("🚀 开始推理...")
        result = await client.infer(
            images=images,
            high_level_prompt="Pick up the red block and organize the workspace",
            low_level_prompt="Move to the block, grasp it",
            state=np.random.randn(32).astype(np.float32),
            generate_subtask=True,
            subtask_refresh_interval=2.0  # 每2秒刷新一次
        )
        
        logger.info(f"✅ 初始推理完成:")
        logger.info(f"   初始子任务: {result.get('subtask')}")
        logger.info(f"   定期刷新已启用: {result.get('subtask_refresh_enabled')}")
        
        # 等待刷新
        logger.info("⏳ 等待子任务刷新...")
        await asyncio.wait_for(listen_task, timeout=10.0)
        
    except asyncio.TimeoutError:
        logger.info("⏰ 测试完成")
    except Exception as e:
        logger.error(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if listen_task:
            listen_task.cancel()
        if client:
            await client.disconnect()
        logger.info(f"📊 总共收到 {refresh_count} 次刷新")


if __name__ == "__main__":
    asyncio.run(quick_test())
