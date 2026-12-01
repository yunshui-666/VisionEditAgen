from langgraph.graph import END, START, StateGraph

from backend.workflow.nodes import NODE_NAMES, Nodes
from backend.workflow.router import next_route
from backend.workflow.state import State


def build_graph(nodes: Nodes, checkpointer):
    graph = StateGraph(State)
    for name in NODE_NAMES:
        graph.add_node(name, nodes.instrument(name))
    graph.add_edge(START, "perception_node")
    graph.add_edge("perception_node", "planner_node")
    graph.add_edge("planner_node", "select_task_node")
    graph.add_conditional_edges("select_task_node", next_route, ["grounding_node", "final_review_node"])
    graph.add_conditional_edges("grounding_node", next_route, ["grounding_node", "mask_node", "reflection_node"])
    graph.add_conditional_edges("mask_node", next_route, ["tool_selection_node", "reflection_node"])
    graph.add_edge("tool_selection_node", "execute_node")
    graph.add_edge("execute_node", "evaluate_node")
    graph.add_edge("refine_node", "evaluate_node")
    graph.add_conditional_edges("evaluate_node", next_route, ["commit_version_node", "reflection_node"])
    graph.add_conditional_edges("reflection_node", next_route,
                                ["grounding_node", "mask_node", "tool_selection_node",
                                 "execute_node", "select_task_node", "refine_node", "output_node"])
    graph.add_conditional_edges("commit_version_node", next_route, ["select_task_node", "refine_node", "output_node"])
    graph.add_conditional_edges("final_review_node", next_route, ["refine_node", "output_node"])
    graph.add_edge("output_node", END)
    return graph.compile(checkpointer=checkpointer)
