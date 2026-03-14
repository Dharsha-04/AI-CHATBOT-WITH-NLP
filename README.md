# AI-CHATBOT-WITH-NLP
CodTech Task 3

*COMPANY*: CODTECH IT SOLUTIONS,

*NAME*: DHARSHANA DEVI S,

*INTERN ID*: CTIS6407,

*DOMAIN*: PYTHON PROGRAMMING,

*DURATION*: 4 WEEKS,

*MENTOR*: NEELA SANTHOSH KUMAR

#DESCRIPTION OF THE TASK 3

A complete Python-based AI Chatbot using NLTK for natural language processing and PyTorch for neural network intent classification. Trainable with custom intents, perfect for beginners learning NLP and deep learning.

Tech Stack:

NLTK - Tokenization & Stemming

PyTorch - Neural Network Model

JSON - Intent patterns & responses

Quick Start
1. Prerequisites

    pip install nltk torch numpy

2. Clone/Download

    Save the single chatbot.py file from this project.

3. Train the Model

    python chatbot.py train

    Output: chatdata.pth (model) + intents.json (patterns)

4. Start Chatting

    python chatbot.py chat

Example conversation:

    You: Hi
    Chatbot: Hello! How can I help?

    You: What's your name?
    Chatbot: I'm a chatbot built with NLTK and PyTorch.

    You: quit
    Chatbot: Goodbye! 

How It Works

    User Input → Tokenize → Stem → Bag-of-Words → Neural Network → Intent → Response

    NLP Preprocessing (NLTK): Breaks sentences into words, stems them

    Bag-of-Words: Converts text to numeric vectors

    Neural Network (PyTorch): 3-layer feedforward predicts intent

    Response Selection: Random response from matched intent

Project Structure

chatbot-project/
│
├── chatbot.py          # Main script (train + chat)
├── chatdata.pth        # Trained model (auto-generated)
├── intents.json        # Intent patterns (auto-generated)
└── README.md          # This file

Example Intents (Pre-loaded)

    greeting - "Hi", "Hello"

    goodbye - "Bye", "See you"

    thanks - "Thank you"

    name - "What's your name?"

    help - "What can you do?"

OUTPUT:

<img width="931" height="496" alt="Image" src="https://github.com/user-attachments/assets/5ffd1745-59ba-448a-b1ae-2f710d5a16b1" />
