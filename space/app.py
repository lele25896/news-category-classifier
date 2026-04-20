import gradio as gr
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

MODEL_ID = "lele25896/news-category-classifier"
MAX_LEN = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_ID)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_ID).to(device)
model.eval()

id2label = model.config.id2label


def predict(headline, description=""):
    text = headline.strip()
    if description.strip():
        text += " " + description.strip()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    return {id2label[i]: float(probs[i]) for i in range(len(id2label))}


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Textbox(label="Headline", placeholder='e.g. "Fed raises rates amid inflation concerns"'),
        gr.Textbox(label="Short Description (optional)", placeholder="Add more context for better accuracy..."),
    ],
    outputs=gr.Label(num_top_classes=5, label="Category"),
    title="News Category Classifier",
    description=(
        "DistilBERT fine-tuned on ~125k HuffPost articles across 10 categories.  \n"
        "**Accuracy: 87.5% | Macro F1: 0.84**"
    ),
    examples=[
        ["Scientists discover new species in the Amazon rainforest", "A team of researchers found the creature deep in the jungle."],
        ["Lakers beat Warriors in overtime thriller", "LeBron James scored 38 points to lead Los Angeles to victory."],
        ["New bill targets healthcare costs for seniors", "The legislation aims to cap out-of-pocket expenses for Medicare recipients."],
        ["Best pasta recipes for a cozy weeknight dinner", "Quick and easy dishes the whole family will love."],
        ["Tech giant announces record quarterly profits", "Revenue surpassed analyst expectations by a wide margin."],
    ],
    theme=gr.themes.Soft(),
)

demo.launch()
