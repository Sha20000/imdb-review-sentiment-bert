import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel


device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.mps.is_available():
    device = torch.device("mps")

print("Using device:", device)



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
    


print("Loading Tokenizer....")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

print("Initializing model...")
model = BERTClassifier(n_classes=2)
model_path = "./best_bert_model6.pth"
model.load_state_dict(torch.load(model_path, map_location=device))
print("Model loaded from", model_path)
model = model.to(device)

model.eval()

def predict_review(review_text):

    encoding = tokenizer(
        review_text,
        add_special_tokens=True,
        max_length=512,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids,attention_mask)
        print(outputs)

        probabilities = torch.softmax(outputs, dim=1)
        print(probabilities)

        prediction = torch.argmax(probabilities, dim=1).item()
        print(prediction)

        confidence = probabilities[0][prediction].item()
        print(confidence)

        neg_prob = probabilities[0][0].item()
        pos_prob = probabilities[0][1].item()


    sentiment = "Positive" if prediction == 1 else "Negative"

    print(f"Review Text: {review_text}")
    print(f"Prediction:{sentiment} ")
    print(f"Confidence: {confidence:.2f}")
    print(f"Probabilities: Negative={neg_prob:.2%}, Positive={pos_prob:.2%}")

    return prediction, confidence


print("\n" + "="*70)
print("TESTING PREDICTIONS")
print("="*70)

# Test review 1
predict_review("This movie is amazing! I loved it!")

# Test review 2
predict_review("Terrible movie. Waste of time.")

# Test review 3
predict_review("Pretty good film with decent acting.")




        