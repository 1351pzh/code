"""
多Agent协同运营自动化系统
基于 LangGraph 实现，场景：热点监测 -> 策略生成 -> 内容发布
"""

import os
from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.checkpoint import MemorySaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import operator

# ================= 配置 =================
# 请设置你的 OpenAI API Key
os.environ["OPENAI_API_KEY"] = "sk-xxx"  # 替换为真实Key
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# ================= 定义状态（多Agent共享） =================
class SystemState(TypedDict):
    # 输入
    user_query: str
    # 各阶段输出
    raw_data: Dict[str, Any]          # 数据分析Agent捕获的热点数据
    strategy: Dict[str, Any]          # 策略Agent生成的策略
    publish_result: Dict[str, Any]    # 执行Agent的发布结果
    # 流程控制
    messages: Annotated[List, operator.add]  # 记录对话历史
    next_step: str

# ================= Agent 1: 数据分析Agent =================
def data_analyst_agent(state: SystemState) -> SystemState:
    """负责抓取并分析当前热点、用户数据"""
    print("\n[数据分析Agent] 正在捕获热点...")
    
    # 模拟从API/爬虫获取数据
    mock_hot_topics = [
        {"topic": "AI Agent 技术突破", "trend_score": 95, "source": "TechCrunch"},
        {"topic": "新能源汽车降价潮", "trend_score": 88, "source": "36氪"},
        {"topic": "五一假期旅游攻略", "trend_score": 92, "source": "小红书"}
    ]
    
    # 使用LLM分析相关性
    analysis_prompt = f"""
    用户需求: {state['user_query']}
    当前热点: {mock_hot_topics}
    请筛选出最适合用于内容运营的2个热点，并以JSON格式返回，
    包含: selected_topics, 推荐理由(简短)。
    """
    response = llm.invoke([SystemMessage(content="你是数据分析专家"), HumanMessage(content=analysis_prompt)])
    
    selected = {"selected_topics": mock_hot_topics[:2], "reason": response.content}
    state["raw_data"] = selected
    state["messages"].append(f"数据分析Agent: {selected}")
    state["next_step"] = "strategy"
    return state

# ================= Agent 2: 策略生成Agent =================
def strategy_agent(state: SystemState) -> SystemState:
    """基于热点数据，生成内容运营策略（标题、渠道、时间）"""
    print("[策略Agent] 正在生成运营策略...")
    
    prompt = f"""
    基于热点数据: {state['raw_data']}
    用户初始需求: {state['user_query']}
    请生成一个完整的内容运营策略，包含：
    1. 内容标题（至少2个备选）
    2. 适合发布的平台（微信/知乎/小红书/抖音）
    3. 建议发布时间（精确到小时）
    以JSON格式输出。
    """
    response = llm.invoke([SystemMessage(content="你是资深运营策略师"), HumanMessage(content=prompt)])
    
    # 模拟策略
    strategy = {
        "titles": ["AI Agent如何改变运营？", "2026运营新范式"],
        "platforms": ["微信公众号", "知乎"],
        "publish_time": "2026-05-05 10:00"
    }
    state["strategy"] = strategy
    state["messages"].append(f"策略Agent: {strategy}")
    state["next_step"] = "executor"
    return state

# ================= Agent 3: 执行Agent =================
def executor_agent(state: SystemState) -> SystemState:
    """实际执行发布操作（模拟发布到各平台）"""
    print("[执行Agent] 正在执行内容发布...")
    
    platform = state["strategy"]["platforms"][0]
    title = state["strategy"]["titles"][0]
    
    # 模拟API调用
    mock_publish = {
        "platform": platform,
        "title": title,
        "status": "success",
        "url": f"https://mp.weixin.qq.com/s/{hash(title)}",
        "published_at": state["strategy"]["publish_time"]
    }
    state["publish_result"] = mock_publish
    state["messages"].append(f"执行Agent: 已在{platform}发布《{title}》")
    state["next_step"] = "finish"
    return state

# ================= 构建流程图（多Agent协同） =================
def should_continue(state: SystemState) -> str:
    """条件路由：判断下一步"""
    if state["next_step"] == "finish":
        return "end"
    return state["next_step"]

def build_workflow():
    workflow = StateGraph(SystemState)
    
    # 添加节点（每个Agent是一个节点）
    workflow.add_node("data_analyst", data_analyst_agent)
    workflow.add_node("strategy", strategy_agent)
    workflow.add_node("executor", executor_agent)
    
    # 设置入口
    workflow.set_entry_point("data_analyst")
    
    # 添加边（顺序流转）
    workflow.add_edge("data_analyst", "strategy")
    workflow.add_edge("strategy", "executor")
    workflow.add_edge("executor", END)
    
    # 编译（带内存检查点，支持长链推理中间状态保存）
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    return app

# ================= 运行示例 =================
if __name__ == "__main__":
    # 初始化系统
    agent_system = build_workflow()
    
    # 用户输入（运营目标）
    initial_state = {
        "user_query": "帮我策划并发布一条关于AI Agent的爆款内容，提升技术社区影响力",
        "raw_data": {},
        "strategy": {},
        "publish_result": {},
        "messages": [],
        "next_step": "start"
    }
    
    # 执行（使用线程ID保存状态，支持断点续跑）
    config = {"configurable": {"thread_id": "ops_run_001"}}
    
    print("=== 多Agent运营系统启动 ===")
    final_state = agent_system.invoke(initial_state, config)
    
    print("\n=== 最终结果 ===")
    print(f"发布结果: {final_state['publish_result']}")
    print(f"\n完整消息流: {final_state['messages']}")