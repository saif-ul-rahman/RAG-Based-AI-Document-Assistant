
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()


def create_rag_chain(vector_store):

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful document assistant.

    Answer the question using ONLY the provided context.

    If the answer is not available in the context,
    say: "I could not find this information in the uploaded document."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    def answer_question(question):

        # Retrieve relevant document chunks
        docs = vector_store.similarity_search(
            question,
            k=4
        )

        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        # Generate answer
        chain = prompt | llm | StrOutputParser()

        answer = chain.invoke({
            "context": context,
            "question": question
        })

        sources = [
            {
                "page": doc.metadata.get("page", 0) + 1,
                "content": doc.page_content
            }
            for doc in docs
        ]

        return answer, sources

    return answer_question
