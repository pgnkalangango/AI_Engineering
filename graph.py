# PART3
import dotenv
from typing import TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

dotenv.load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7
)


class ContentState(TypedDict):
    topic: str
    draft: str
    score: int
    feedback: str
    revision_count: int


def write_draft(state: ContentState):
    prompt = f"Write a short paragraph about: {state['topic']}"

    if state.get('feedback'):
        prompt += f'\n\nPrevious feedback to address: {state["feedback"]}'

    response = llm.invoke(prompt)

    return {
        'draft': response.content,
        'revision_count': state['revision_count'] + 1
    }


def review_draft(state: ContentState):
    prompt = f'''Rate this paragraph from 1-10 and give one sentence of feedback. Be very strict.
    Paragraph: {state["draft"]}

    Respond in exactly this format:
    Score: <number>
    Feedback: <text>'''

    response = llm.invoke(prompt)
    text = response.content

    score_line = [line for line in text.split(
        '\n') if line.startswith('Score:')][0]
    feedback_line = [line for line in text.split(
        '\n') if line.startswith('Feedback:')][0]

    score = int(score_line.replace('Score:', '').strip())
    feedback = feedback_line.replace('Feedback:', '').strip()

    return {
        'score': score,
        'feedback': feedback
    }


def should_revise(state: ContentState):
    if state['score'] >= 11:
        return END

    if state['revision_count'] >= 3:
        return END

    return 'write_draft'


builder = StateGraph(ContentState)

builder.add_node('write_draft', write_draft)
builder.add_node('review_draft', review_draft)

builder.add_edge(START, 'write_draft')
builder.add_edge('write_draft', 'review_draft')

builder.add_conditional_edges('review_draft', should_revise)

graph = builder.compile()

result = graph.invoke({
    'topic': 'AI Engineering',
    'draft': '',
    'score': 0,
    'feedback': '',
    'revision_count': 0
})

print(f"Final draft ({result['revision_count']}) revision(s): \n")
print(result['draft'])
print(f"\n Final Score: {result['score']}")


# PART2
# from langgraph.graph import StateGraph, END


# def add(state):
#     return state + 1


# def multiply(state):
#     return state * 2


# def should_continue(state):
#     return END if state > 10 else 'multiply'

# # Start -> Multiply -> Add -> Conditional Decision


# workflow = StateGraph(int)

# workflow.add_node(multiply)
# workflow.add_node(add)

# workflow.add_edge('multiply', 'add')
# workflow.add_conditional_edges('add', should_continue)
# workflow.set_entry_point('multiply')

# app = workflow.compile()
# print(app.invoke(1))


# PART1
# from typing import TypedDict
# from langgraph.graph import START, StateGraph


#  class Essay(TypedDict):
#     topic: str
#     content: str | None
#     score: float | None


# def write_essay(essay: Essay):
#     return {
#         'content': f'The essay is about {essay['topic']}'
#     }


# def score_essay(essay: Essay):
#     return {
#         'score': 10
#     }


# # Start -> Write Essay -> Score Essay
# builder = StateGraph(Essay)

# builder.add_node(write_essay)
# builder.add_node(score_essay)

# builder.add_edge(START, 'write_essay')
# builder.add_edge('write_essay', 'score_essay')

# graph = builder.compile()

# state = graph.invoke({
#     'topic': 'AI Engineering',
#     'content': None,
#     'score': None
# })

# print(state)
