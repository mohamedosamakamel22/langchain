from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """
    Mohamed Aboutrika (Arabic: محمد محمد محمد أبو تريكة; born 7 November 1978) is an Egyptian retired professional footballer who played as an attacking midfielder and a forward. He was voted first place in the African Footballer of the Year award in 2008, and was one of five nominees for the 2006 award, and one of the ten nominated for the 2013 award. He is widely regarded as one of the greatest African and Arab players of all time.

Aboutrika won the African Cup of Nations in 2006 with the Egyptian national team. He also scored the winning goal to help Egypt win the 2008 Africa Cup of Nations. He helped his club Al Ahly to win the bronze medal in the FIFA Club World Cup in 2006.[2]

Off the pitch, he has been noted for both various humanitarian efforts as well as his philanthropy in Egypt.[3]
    """
    summary_template="""
    given the information {information} about a person I want you to create:
    1. A short summary
    2- 2 interesting facts about him
    """
    summary_prompt_template=PromptTemplate(
        input_variables=["information"],template=summary_template
    )
    # llm=ChatOpenAI(temperature=0,model="gpt-5")
    llm=ChatOllama(temperature=0,model="gemma3:270m")
    chain=summary_prompt_template | llm
    response=chain.invoke( input={"information":information})
    print(response.content)



if __name__ == "__main__":
    main()
