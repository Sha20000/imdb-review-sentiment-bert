import sys
import torch
from torch.utils.data import Dataset, DataLoader,random_split
import torch.nn as nn
from transformers import BertTokenizer, BertModel
from datasets import load_dataset
from tqdm import tqdm

device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.mps.is_available():
    device = torch.device("mps")

print("Using device:", device)


print("Loading IMDB dataset...")
dataset = load_dataset("imdb")
train_data = dataset['train']
test_data = dataset['test']

print(train_data)
print(test_data)


tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')


class IMDBDataset(Dataset):
    
    def __init__(self,data,tokenizer,max_lenghth=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_lenghth

    def __len__(self):
        return len(self.data)
        print(len(self.data))

    def __getitem__(self,idx):

        text = self.data[idx]['text']
        label = self.data[idx]['label']

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )    

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)

        }
    

print("Creating Datasets....")
train_dataset = IMDBDataset(train_data,tokenizer,max_lenghth=512)
test_dataset = IMDBDataset(test_data,tokenizer,max_lenghth=512)



train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
print("Train dataset size:", len(train_dataset))
print("Validation dataset size:", len(val_dataset))
print("Test dataset size:", len(test_dataset))

#Create DataLoaders

train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_dataloader = DataLoader(test_dataset, batch_size=8, shuffle=False)

class BERTClassifier(nn.Module):

    def __init__(self,n_classes=2,dropout=0.3):
        super(BERTClassifier,self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')

        #Freeze Bert parameters
        for param in self.bert.parameters():
            param.requires_grad = False   

        #Classification head
        self.classifier = nn.Sequential(
             
             nn.Linear(768,256),
             nn.ReLU(),
             nn.Dropout(dropout),
             nn.Linear(256,n_classes)
              



        )  

    def forward(self,input_ids,attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )     

        pooled_output = outputs.pooler_output
        return self.classifier(pooled_output)



print("Initializing model...")
model = BERTClassifier(n_classes=2)
model = model.to(device)

#Optimizer and loss function
optimizer = torch.optim.Adam(model.parameters(),lr=2e-5)
loss_fn = nn.CrossEntropyLoss()

#Training loop
num_epochs = 7
best_val_acc = 0 

for epoch in range(num_epochs):
    print(f"\n Epoch {epoch+1}/{num_epochs}")
    print("-"*20)
    
    #Training phase 
    model.train()
    model.bert.eval() # Keep BERT in eval mode to freeze its parameters

    train_loss = 0
    train_correct = 0
    train_total = 0

    for batch in tqdm(train_dataloader,desc="Training"):

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()

        outputs = model(input_ids,attention_mask)
        loss = loss_fn(outputs,labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        predictions = torch.argmax(outputs,dim=1)
        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    train_acc = train_correct / train_total
    avg_train_loss = train_loss / len(train_dataloader)

    print(f"Training Loss: {avg_train_loss:.4f}")
    print(f"Training Accuracy: {train_acc:.4f}")
              

    #Validation phase
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for batch in tqdm(val_dataloader, desc="Validation"):

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids,attention_mask)
            loss = loss_fn(outputs,labels)

            val_loss += loss.item()
            predictions = torch.argmax(outputs,dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_acc = val_correct / val_total
    avg_val_loss = val_loss / len(val_dataloader)

    print(f"Validation Loss: {avg_val_loss:.4f}")    
    print(f"Validation Accuracy: {val_acc:.4f}")    

    #Save best model

    if val_acc > best_val_acc:        
        best_val_acc = val_acc
        torch.save(model.state_dict(),f"best_bert_model{epoch}.pth")
        print(f"Saved Best Model with Validation Accuracy: {val_acc:.4f}")

print("\nTraining complete.")
print(f"Best Validation Accuracy: {best_val_acc:.4f}")    









    
