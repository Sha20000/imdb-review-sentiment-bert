from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel

app = Flask(__name__)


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
      

        probabilities = torch.softmax(outputs, dim=1)
       

        prediction = torch.argmax(probabilities, dim=1).item()


        confidence = probabilities[0][prediction].item()

        neg_prob = probabilities[0][0].item()
        pos_prob = probabilities[0][1].item()


    sentiment = "Positive" if prediction == 1 else "Negative"

    

    return {

        'sentiment': sentiment,
        'label': prediction,
        'confidence': confidence,
        'negative_probability': neg_prob,
        'positive_probability': pos_prob

    }


print("\n" + "="*70)


@app.route('/')
def home():
    """Show the web interface."""

    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API ENDPOINT PREDICTION"""

    try: 
        data = request.get_json()
        text = data.get('text','')

        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        result = predict_review(text)

        return jsonify(result)
    
    except Exception as e:
        print("Error during prediction:", str(e))
        return jsonify({'error': 'An error occurred during prediction'}), 500
    


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 BERT Sentiment Analysis Server Starting...")
    print("="*70)
    print(f"📍 Open your browser and go to: http://localhost:4001")
    print(f"💡 Press Ctrl+C to stop the server")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=4001)




        