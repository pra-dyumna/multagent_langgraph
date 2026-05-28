from graph.workflow import graph

response = graph.invoke({
    "user_query": "Build a FastAPI authentication API"
})

print(response["final_output"])