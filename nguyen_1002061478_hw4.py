import pandas as pd
import numpy as np
import re
from collections import Counter

def load(file_path):
    print("--- Data Exploration ---")
    df = pd.read_csv(file_path, names =['category','description'], header =None)
    df.dropna(inplace=True)

    print("\nClass Distribution:")
    print(df['category'].value_counts())

    return df

def preprocess_text(text):
    text = str(text).lower()
    text=re.sub(r'[^a-z\s]','',text)
    tokens = text.split()

    stop_words = {'the','and','is','in','it','of','to','for','with','on','at','by','this','that'}
    tokens = [t for t in tokens if t not in stop_words]
    return " ".join(tokens)
def extract_features(df,vocab_size=1000):
    print("\n--- Feature Extraction---")
    df['clean_text']=df['description'].apply(preprocess_text)

    all_tokens= " ".join(df['clean_text']).split()
    word_counts = Counter(all_tokens)
    vocab = [word for word, count in word_counts.most_common(vocab_size)]
    word_to_idx = {word: i for i, word in enumerate(vocab)}

    def vectorize(text):
        vec=np.zeros(len(vocab))
        for word in text.split():
            if word in word_to_idx:
                vec[word_to_idx[word]] +=1
        return vec
    X = np.stack(df['clean_text'].apply(vectorize).values)
    X=np.hstack([np.ones((X.shape[0],1)),X])
    target_mapping = {val: i for i , val in enumerate(df['category'].unique())}
    y=df['category'].map(target_mapping).values

    return X, y, target_mapping

class LogisticRegressionScratch:
    def __init__(self,lr=0.1,n_iters=200):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
    def sigmoid(self,z):
        return 1/ (1+np.exp(-np.clip(z,-250,250)))
    def fit(self,X,y):
        n_samples,n_features = X.shape
        self.weights = np.zeros(n_features)

        for _ in range(self.n_iters):
            linear_model = np.dot(X,self.weights)
            y_predicted = self.sigmoid(linear_model)
            dw = (1/n_samples)*np.dot(X.T,(y_predicted - y))
            self.weights -= self.lr * dw
    def predictp(self,X):
        return self.sigmoid(np.dot(X,self.weights))
def train(X,y,num_classes):
    classifers = []
    for i in range(num_classes):
        binary_y = (y==i).astype(int)
        model = LogisticRegressionScratch(lr = 0.5, n_iters=300)
        model.fit(X, binary_y)
        classifers.append(model)
    return classifers
def predicto(classifers,X):
    probas =np.array([model.predictp(X) for model in classifers]).T
    return np.argmax(probas,axis=1)

def calculate_metrics(y_true,y_pred,num_classes):
    accuracy = np.mean(y_true == y_pred)
    cm = np.zeros((num_classes,num_classes),dtype=int)
    for t, p in zip(y_true,y_pred):
        cm[t,p] += 1

    precisions,recalls,f1s = [], [], []
    for i in range(num_classes):
        tp = cm[i,i]
        fp = np.sum(cm[:,i]) - tp
        fn = np.sum(cm[i,:])- tp

        p = tp/ (tp + fp) if (tp + fp ) > 0 else 0
        r = tp/ (tp + fn) if (tp + fn ) > 0 else 0
        f = 2*(p*r)/(p+r) if (p+r) > 0 else 0
        precisions.append(p);recalls.append(r);f1s.append(f)
    return accuracy, np.mean(precisions),np.mean(recalls),np.mean(f1s),cm

def cross_validate(X,y,num_classes,folds=10):
    print("\n--- 10-Fold Cross-Validation ---")
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    fold_sizes = len(indices) // folds
    result = []
    for i in range(folds):
        text_idx = indices[i*fold_sizes : (i+1)*fold_sizes]
        train_idx = np.concatenate([indices[:i*fold_sizes], indices[(i+1)*fold_sizes:]])
        X_train , X_test = X[train_idx], X[text_idx]
        y_train , y_test = y[train_idx], y[text_idx]

        models = train(X_train,y_train,num_classes)
        preds = predicto(models,X_test)
        acc,p,r,f1,_=calculate_metrics(y_test,preds,num_classes)
        result.append([acc,p,r,f1])
        print(f"Fold {i+1} Accuracy: {acc:.4f}")
    return np.mean(result,axis=0)

if __name__ == "__main__":
    df = load('ecommerceDataset.csv')
    df_sample = df.sample(n=5000,random_state=42).reset_index(drop=True)

    X,y, mapping = extract_features(df_sample)
    num_classes = len(mapping)
    avg_metrics = cross_validate(X,y,num_classes)
    print("\n Final Average Results:")

    print(f"Accuracy: {avg_metrics[0]:.4f}")
    print(f"Precision: {avg_metrics[1]:.4f}")
    print(f"Recall: {avg_metrics[2]:.4f}")
    print(f"F1-Score: {avg_metrics[3]:.4f}")