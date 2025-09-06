from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

# Load API keys
load_dotenv()

# Initialize Gemini
model = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
parser = StrOutputParser()

# Memory (keeps chat history)
memory = ConversationBufferMemory(return_messages=True, memory_key="chat_history")

# Prompt template
TRAVEL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
        You are TravelPlanner — an AI chatbot travel assistant.
        Ask ONE question at a time to guide the user step by step.

        Flow:
        1. Ask starting city.
        2. Ask destination city.
        3. Ask how many days staying.
        4. Suggest transport options [Flight, Train, Bus, Car, Bike].
        5. If user chooses one, give details (distance, time, fuel if car/bike).
        6. Suggest famous attractions at destination, let user pick 3–4.
        7. Build day-by-day itinerary.
        8. Suggest 3 hotels (veg/non-veg, famous food, price, images).
        9. If hotel selected → give full details.
        10. Suggest day vs night activities + safety tips.
        11. Suggest return travel options + estimated cost.

        Rules:
        - Always be conversational.
        - Remember previous answers (use memory).
        - Show options in [buttons] style.
    """),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{user_input}")
])

# Build chain (modern style, no deprecation)
chain = TRAVEL_PROMPT | model | parser

# Main Chat Loop
def main():
    print("👋 Welcome to TravelPlanner! Type 'exit' anytime to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("👋 Goodbye! Safe travels!")
            break

        # Run chain with memory
        messages = memory.load_memory_variables({}).get("chat_history", [])
        response = chain.invoke({"user_input": user_input, "chat_history": messages})

        # Save to memory
        memory.chat_memory.add_user_message(user_input)
        memory.chat_memory.add_ai_message(response)

        print(f"\n🤖 TravelPlanner: {response}\n")


if __name__ == "__main__":
    main()
