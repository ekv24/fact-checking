"""Typed operations called by the deterministic controller, visible as Langfuse tools."""
from .contracts import Critique, EvidenceBatch, Extraction, QueryPlan, WebQueryPlan
from .langfuse_client import observe


NAMES = {
    Extraction: "extract_claims",
    WebQueryPlan: "generate_queries",
    QueryPlan: "generate_queries",
    Critique: "review_relevance",
    EvidenceBatch: "extract_evidence",
}


async def model_tool(llm, schema, instruction, data):
    with observe(NAMES[schema], data) as tool:
        result = await llm.ask(schema, instruction, data)
        tool.update(output=result.model_dump())
        return result


async def search_tool(name, branch, queries, limit, seen):
    inputs = {"queries": queries, "limit": limit, "already_seen": sorted(seen)}
    with observe("search_" + name, inputs) as tool:
        result = await branch.search(queries, limit, seen)
        tool.update(output={"steps": result.steps, "candidates": [d.id for d in result.candidates]},
                    level="DEFAULT" if result.complete else "WARNING")
        return result
