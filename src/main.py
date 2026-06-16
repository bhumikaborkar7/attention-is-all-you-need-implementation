import os
import math
import torch
import torch.nn as nn
import sentencepiece as spm
import sacrebleu
import random
import numpy as np

seed = 42 #fixed number for same results every run

#fixing python; numpy randomness
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

base = os.path.dirname(__file__) # folder where this file is
data = os.path.join(base, "train_1k.txt")  # dataset file path
rpath = os.path.join(base, "..", "results", "bleu.txt")  # output file path

def pad(x, mlen=20): #making all sequences of same len
    if len(x)>mlen:
        return x[:mlen] #cutting extra tokens
    return x+[0]*(mlen-len(x)) #adding 0 if short


if not os.path.exists(os.path.join(base,"tokenizer.model")):
    spm.SentencePieceTrainer.train( input=data, modelprefix=os.path.join(base,"tokenizer"), vocabsize=2000,
        modeltype="bpe")  #train bpe tokenizer on data  

sp=spm.SentencePieceProcessor()  #instantiate tokenizer processor
sp.load(os.path.join(base,"tokenizer.model")) #load trained tokenizer model

pairs=[]  #list to store sentence pairs
with open(data,"r",encoding="utf-8") as f: 
    for line in f:  #looping thru each line
        en,de=line.strip().split("\t")
        pairs.append((en,de)) #split english and german by tab
pairs=pairs[:1000]  # sliceing list to use first 1000 pairs

class embed(nn.Module):
    def __init__(self,vocab,d): 
        super().__init__()  #call parent nn.Module initializer
        self.e=nn.Embedding(vocab,d)  #createing a word to vector lookup table

    def forward(self,x): #automatically runs when u pass data thru this layer
        return self.e(x) #swapping word ids for math vectros

class pos(nn.Module): #layers tht adds word order info
    def __init__(self,d,mlen=500): #setting up position math
        super().__init__()  #initialize pytorch module
        pe = torch.zeros(mlen,d) #creating grid of 0s
        pos=torch.arange(0,mlen).unsqueeze(1) #list of no.s
        div=torch.exp(torch.arange(0,d,2)*(-math.log(10000.0)/d)) #angle scalling factor
        pe[:,0::2]=torch.sin(pos*div) #fill even slots with sin
        pe[:,1::2]=torch.cos(pos*div)#fill odd slots with cos values
        self.pe=pe.unsqueeze(0) #add etc dimensions for batches 

    def forward(self,x):  #running the layer
        return x+self.pe[:,:x.size(1)]  #adding position values to word vector 

class Attention(nn.Module):  #layer tht helps foccusing on related words
    def __init__(self,d):  #setup attention vector
        super().__init__() #initialize pytorch module
        self.q=nn.Linear(d,d) #query layer= what word wants
        self.k=nn.Linear(d,d) #key layer=what word contains
        self.v = nn.Linear(d,d) #value layer= actual word content

    def forward(self,x): #run attention logic 
        q=self.q(x) #get quries
        k=self.k(x) #get keys
        v=self.v(x) # get calues
        scores=torch.matmul(q,k.transpose(-2,-1))/math.sqrt(q.size(-1)) #match queries to keys
        attn=torch.softmax(scores,dim=-1) #convert scores to %
        return torch.matmul(attn,v) #mix values based on %

class Block(nn.Module):  #transformer layer block
    def __init__(self,d): #setup block layers 
        super().__init__() #initiale pytorch module
        self.attn=Attention(d) #add attention layer
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.ReLU(),nn.Linear(4*d,d)) #adding mini network; expanding size; filtering -ve values; shrinking back to size
        self.n1 = nn.LayerNorm(d) #1st standard normalizer 
        self.n2 = nn.LayerNorm(d) #2nd standard normalizer

    def forward(self, x): #run data thru block
        x=self.n1(x+self.attn(x)) #do attention, add original, normalize
        x=self.n2(x+self.ff(x)) #do mini network, add original, normalize
        return x #return clean features

class Model(nn.Module):
    def __init__(self,vocab,d=128): 
        super().__init__()
        self.emb=embed(vocab,d) #word to vector layer
        self.pos=pos(d) # position tracking layer
        self.enc=Block(d) #encode bloack= for reading data
        self.dec=Block(d) #decoder block= translates text
        self.out=nn.Linear(d, vocab) #maps back to actual vocab

    def forward(self,x):
        x=self.emb(x) 
        x=self.pos(x) 
        x=self.enc(x)
        x=self.dec(x)
        return self.out(x)  #guessing vocab words

def encode(text): #converting raw strings to numbers
    ids=sp.encode(text) 
    ids=pad(ids, mlen=20)
    return torch.tensor(ids,dtype=torch.long) #converting lists to pytorch tensor

data=[(encode(en),encode(de)) for en,de in pairs] #encoding text pairs to tensors

vocabsize=2000 #size of vocab dictionary
model=Model(vocabsize)  #creating model instance
loss_fn=nn.CrossEntropyLoss() #tool to score mistakes
opt=torch.optim.Adam(model.parameters(),lr=0.001)  #tool to update model weights


model.train()  

for epoch in range(3):  #training 3 times over the whole data set
    total_loss=0 #reseting mistake score for each round

    for src,tgt in data: 
        opt.zero_grad()     
        src=src.unsqueeze(0) #adjustin shape for model batching
        tgt=tgt.unsqueeze(0)
        out=model(src) #feeding source in the model for prediction
        mlen=min(out.size(1), tgt.size(1))
        out=out[:,:mlen,:]  #trimming prediction and answer len
        tgt=tgt[:,:mlen]
        loss=loss_fn(out.reshape(-1,vocabsize),tgt.reshape(-1)) #calculating total mistake score
        loss.backward() #calculate of to fix mistakes
        opt.step() #updatin model parts to fix errors
        total_loss+=loss.item()  #add up mistakes val
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")
model.eval()  
refs = []  #storing correct answers here
hyps = []  #storing model answers here
with torch.no_grad():
    for src,tgt in data[:500]:  #testing on 1st 500 data
        src=src.unsqueeze(0) 
        out=model(src) #getting the models prediction
        pred=torch.argmax(out,dim=-1).squeeze(0) #grabbing highest score word prediction
        hyp=sp.decode(pred.tolist())  #ai numbers to string
        ref=sp.decode(tgt.tolist()) #target no.s to string
        hyps.append(hyp) #save ai text
        refs.append(ref) #save correct text
bleu=sacrebleu.corpus_bleu(hyps,[refs]) #calculating final accuracy score
os.makedirs(os.path.dirname(rpath),exist_ok=True)
with open(rpath,"w",encoding="utf-8") as f:
    f.write(f"BLEU score:{bleu.score}\n")
print("\nFINAL BLEU:",bleu.score)
print("Saved to:",rpath)