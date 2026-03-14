import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import nltk
from nltk.stem.porter import PorterStemmer
import sys
import os

# Robust NLTK download
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        print("Downloading NLTK punkt_tab...")
        nltk.download('punkt_tab', quiet=True)
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt...")
        nltk.download('punkt', quiet=True)
    print("NLTK data ready!")

download_nltk_data()

stemmer = PorterStemmer()

# Intents data (expandable)
INTENTS_DATA = {
    "intents": [
        # Existing ones...
        {"tag": "greeting", "patterns": ["Hi", "Hey", "How are you?", "Hello"], "responses": ["Hello!", "Hi there!"]},
        {"tag": "goodbye", "patterns": ["Bye", "Goodbye"], "responses": ["Bye!", "See you!"]},
        
        # NEW: Weather questions
        {"tag": "weather", "patterns": ["What's the weather?", "Is it raining?", "How's the weather today?"], 
         "responses": ["It's sunny in Coimbatore today!", "Check a weather app for live updates."]},
        
        # NEW: Time questions
        {"tag": "time", "patterns": ["What time is it?", "What’s the time?", "Tell me the time"], 
         "responses": ["It's around evening now (6 PM IST).", "Time flies when chatting!"]},
        
        # NEW: Age/location
        {"tag": "about_you", "patterns": ["Where are you from?", "How old are you?", "Your location?"], 
         "responses": ["I'm from the cloud!", "Age: Timeless AI."]},
        
        # NEW: Coding help (for you!)
        {"tag": "coding", "patterns": ["Help with Python", "CSS issue", "HTML code", "Web development"], 
         "responses": ["Try Stack Overflow!", "Check MDN for CSS/HTML.", "What's the error?"]},
        
        # NEW: Food
        {"tag": "food", "patterns": ["Recommend food", "What to eat", "Tamil Nadu food"], 
         "responses": ["Try idli-sambar!", "Dosa from Coimbatore stalls."]},
        
        # NEW: Default fallback
        {"tag": "fallback", "patterns": ["Anything else"], "responses": ["Interesting! Tell me more.", "Not sure, ask something else."]}
    ]
}


def tokenize(sentence):
    return nltk.word_tokenize(sentence)

def stem(word):
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, all_words):
    sentence_words = [stem(word) for word in tokenized_sentence]
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, w in enumerate(all_words):
        if w in sentence_words:
            bag[idx] = 1.0
    return bag

class ChatDataset(Dataset):
    def __init__(self, X_train, y_train):
        self.n_samples = len(X_train)
        self.x_data = X_train
        self.y_data = y_train

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.n_samples

class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = self.relu(out)
        out = self.l3(out)
        return out

def train():
    print("Training the chatbot...")
    with open('intents.json', 'w') as f:
        json.dump(INTENTS_DATA, f, indent=4)
    
    with open('intents.json', 'r') as f:
        intents = json.load(f)

    all_words = []
    tags = []
    xy = []
    for intent in intents['intents']:
        tag = intent['tag']
        tags.append(tag)
        for pattern in intent['patterns']:
            w = tokenize(pattern)
            all_words.extend(w)
            xy.append((w, tag))

    ignore_words = ['?', '.', '!']
    all_words = [stem(w) for w in all_words if w not in ignore_words]
    all_words = sorted(set(all_words))
    tags = sorted(set(tags))

    X_train = []
    y_train = []
    for (pattern_sentence, tag) in xy:
        bag = bag_of_words(pattern_sentence, all_words)
        X_train.append(bag)
        label = tags.index(tag)
        y_train.append(label)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    num_epochs = 1000
    batch_size = 8
    learning_rate = 0.001
    input_size = len(X_train[0])
    hidden_size = 8
    output_size = len(tags)

    dataset = ChatDataset(X_train, y_train)
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = NeuralNet(input_size, hidden_size, output_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        for (words, labels) in train_loader:
            words = words.to(device)
            labels = labels.to(device, dtype=torch.long)
            outputs = model(words)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 200 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

    data = {
        "model_state": model.state_dict(),
        "input_size": input_size,
        "hidden_size": hidden_size,
        "output_size": output_size,
        "all_words": all_words,
        "tags": tags
    }
    torch.save(data, "chatdata.pth")
    print("✅ Training complete! Run 'python chatbot.py chat' to test.")

def chat():
    if not os.path.exists("chatdata.pth"):
        print("❌ No model found! Run 'python chatbot.py train' first.")
        return

    print("🤖 Chatbot ready! Type 'quit' to exit.")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open('intents.json', 'r') as f:
        intents = json.load(f)

    data = torch.load("chatdata.pth")
    input_size = data["input_size"]
    hidden_size = data["hidden_size"]
    output_size = data["output_size"]
    all_words = data['all_words']
    tags = data['tags']
    model_state = data["model_state"]

    model = NeuralNet(input_size, hidden_size, output_size).to(device)
    model.load_state_dict(model_state)
    model.eval()

    while True:
        try:
            sentence = input("You: ")
            if sentence.lower() == "quit":
                print("Chatbot: Goodbye! 👋")
                break

            sentence_words = tokenize(sentence)
            X = bag_of_words(sentence_words, all_words)
            X = X.reshape(1, X.shape[0])
            X = torch.from_numpy(X).to(device)

            output = model(X)
            _, predicted = torch.max(output, dim=1)
            tag = tags[predicted.item()]

            probs = torch.softmax(output, dim=1)
            prob = probs[0][predicted.item()]
            if prob.item() > 0.75:
                for intent in intents['intents']:
                    if tag == intent["tag"]:
                        print(f"Chatbot: {random.choice(intent['responses'])}")
                        break
            else:
                print("Chatbot: Sorry, I didn't get that. Try something else!")
        except KeyboardInterrupt:
            print("\nChatbot: Bye!")
            break
        except Exception as e:
            print(f"Chatbot: Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python chatbot.py [train|chat]")
        sys.exit(1)
    mode = sys.argv[1].lower()
    if mode == "train":
        train()
    elif mode == "chat":
        chat()
    else:
        print("Usage: python chatbot.py [train|chat]")
