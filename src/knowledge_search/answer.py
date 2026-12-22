"""Answer a question from the documents, or decline.

The steps are a LangGraph graph, so the single retry and both endings are explicit:

    search -> judge -> write -> check -> answer
      ^         |                  |
      +- reword +----> decline <---+
"""

from collections.abc import Sequence
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from knowledge_search.model import ChatModel
from knowledge_search.search import Hit, SearchEngine
from knowledge_search.tracing import trace

MAX_SEARCHES = 2
SOURCES = 6

JUDGE = """Decide whether the numbered sources contain the facts needed to answer the question.
If they do not, suggest a different search query that might find them."""
WRITE = """Answer the question using only the numbered sources. Write the answer as short claims.
For each claim, list the numbers of the sources that state it. Include every detail the question
asks for. If sources disagree, say so and cite both."""
CHECK = """For each numbered claim, decide whether the sources it cites state it. Be strict: a
claim that adds or changes any fact is not supported. Return one verdict per claim, in order."""


class Judgement(BaseModel):
    enough: bool = Field(description="True if the sources contain the needed facts")
    better_query: str = Field(description="Another search query, or empty if enough is true")


class Claim(BaseModel):
    text: str
    sources: list[int] = Field(description="Numbers of the sources that state this claim")


class Draft(BaseModel):
    claims: list[Claim]


class Verdicts(BaseModel):
    supported: list[bool] = Field(description="One entry per claim, in order")


class Answer(BaseModel):
    question: str
    declined: bool
    text: str
    sources: list[Hit] = []
    # What the model was shown, kept for evaluation even when it declined.
    retrieved: list[Hit] = []


class State(TypedDict, total=False):
    question: str
    groups: Sequence[str]
    query: str
    searches: int
    hits: list[Hit]
    enough: bool
    claims: list[Claim]
    supported: bool


DECLINED = "I could not find an answer in the documents you have access to."


def format_sources(hits: Sequence[Hit]) -> str:
    return "\n\n".join(
        f'<source number="{number}" title="{hit.title}">\n{hit.passage}\n</source>'
        for number, hit in enumerate(hits, start=1)
    )


class Answerer:
    def __init__(self, engine: SearchEngine, model: ChatModel) -> None:
        self._engine = engine
        self._model = model
        graph = StateGraph(State)
        graph.add_node("search", self._search)
        graph.add_node("judge", self._judge)
        graph.add_node("write", self._write)
        graph.add_node("check", self._check)
        graph.add_edge(START, "search")
        graph.add_edge("search", "judge")
        graph.add_conditional_edges("judge", self._after_judge)
        graph.add_edge("write", "check")
        graph.add_edge("check", END)
        self._graph = graph.compile()

    def answer(self, question: str, groups: Sequence[str]) -> Answer:
        with trace("answer question", question) as output:
            answer = self._run(question, groups)
            output.update(text=answer.text, declined=answer.declined)
        return answer

    def _run(self, question: str, groups: Sequence[str]) -> Answer:
        state = self._graph.invoke(
            {"question": question, "query": question, "groups": groups, "searches": 0}
        )
        hits = state["hits"]
        if not state.get("supported"):
            return Answer(question=question, declined=True, text=DECLINED, retrieved=hits)

        # Renumber, so the reader sees only the sources that were used, starting from 1.
        used = list(dict.fromkeys(n for claim in state["claims"] for n in claim.sources))
        numbers = {old: new for new, old in enumerate(used, start=1)}
        text = " ".join(
            claim.text + "".join(f" [{numbers[n]}]" for n in dict.fromkeys(claim.sources))
            for claim in state["claims"]
        )
        sources = [hits[n - 1] for n in used]
        return Answer(question=question, declined=False, text=text, sources=sources, retrieved=hits)

    def _search(self, state: State) -> State:
        hits = self._engine.search(state["query"], state["groups"], SOURCES)
        return {"hits": hits, "searches": state["searches"] + 1}

    def _judge(self, state: State) -> State:
        if not state["hits"]:
            return {"enough": False, "query": state["question"]}
        task = f"{JUDGE}\n\nQuestion: {state['question']}"
        judgement = self._model.ask(format_sources(state["hits"]), task, Judgement)
        return {
            "enough": judgement.enough,
            "query": judgement.better_query.strip() or state["question"],
        }

    def _after_judge(self, state: State) -> Literal["write", "search", "__end__"]:
        if state["enough"]:
            return "write"
        # Searching again with the same words would return the same documents.
        can_retry = state["searches"] < MAX_SEARCHES and state["query"] != state["question"]
        return "search" if can_retry else END

    def _write(self, state: State) -> State:
        task = f"{WRITE}\n\nQuestion: {state['question']}"
        return {"claims": self._model.ask(format_sources(state["hits"]), task, Draft).claims}

    def _check(self, state: State) -> State:
        claims, hits = state["claims"], state["hits"]
        # Checks that need no model come first: every claim must cite sources that exist.
        numbers = range(1, len(hits) + 1)
        if not claims or not all(
            claim.sources and all(n in numbers for n in claim.sources) for claim in claims
        ):
            return {"supported": False}
        listed = "\n".join(
            f"{number}. {claim.text} (cites {', '.join(map(str, claim.sources))})"
            for number, claim in enumerate(claims, start=1)
        )
        task = f"{CHECK}\n\nClaims:\n{listed}"
        verdicts = self._model.ask(format_sources(hits), task, Verdicts).supported
        return {"supported": len(verdicts) == len(claims) and all(verdicts)}
