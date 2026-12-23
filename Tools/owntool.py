from langchain.tools import tool


@tool#decorator for creating tool
def get_greeting(name:str)->str:
    """
    Generate a greeting msg for user
    """
    
    
    return f"Hello {name} welcome to AI world"

result=get_greeting.invoke({"name":"Vedant"})
print(result)
#to know about search tool 
print(get_greeting.name)
print(get_greeting.description)
print(get_greeting.args)