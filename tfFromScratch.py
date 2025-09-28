""" age,affordibility,bought_insurance
22,1,0 
25,0,0
47,1,1
52,0,0
46,1,1
56,1,1
55,0,0
60,0,1
62,1,1
61,1,1
18,1,0
28,1,0
27,0,0
29,0,0
49,1,1
55,1,1
25,0,1
58,1,1
19,0,0
18,1,0
21,1,0
26,0,0
40,1,1
45,1,1
50,1,1
54,1,1
23,1,0 """
import pandas as pd
import numpy as np
def log_loss(y_true,y_predicted):
  epsilon = 1e-15
  y_predicted_newf = [max(i,epsilon) for i in y_predicted]
  y_predicted_newf = [min(i,1-epsilon) for i in y_predicted_newf]
  y_predicted_newf = np.array(y_predicted_newf)
  return -np.mean(y_true * np.log(y_predicted_newf)+(1-y_true)*np.log(1-y_predicted_newf))
def sigmoid_numpy(x):
    return 1 / (1 + np.exp(-x))
df  = pd.read_csv("C:\\Pandas\\insurance_data.csv")
df['age'] = df['age']/100
class myNN:
    def __init__(self):
        self.w1 = 1 
        self.w2 = 1
        self.bias = 0
    def fit(self, df , truth , epochs , loss_thresold):
        self.w1 , self.w2 , self.bias = self.gradient_descent(df['age'] , df['affordibility'],truth,epochs,loss_thresold)

    def predict(self , X_test):
        weighted_sum = self.w1 * X_test['age'] + self.w2 * X_test['affordibility'] + self.bias 
        return sigmoid_numpy(weighted_sum)
    def gradient_descent(self,age, affordability,y_true,epochs,loss_threshold):
        w1 = w2 = 1
        bias = 0
        rate = 0.5
        n = len(age)
        for i in range(epochs):
            weighted_sum = (w1 * age + w2 * affordability) + bias
            y_predicted = sigmoid_numpy(weighted_sum)
            loss = log_loss(y_true,y_predicted)

            w1d = (1/n) * np.dot(np.transpose(age),(y_predicted - y_true))
            w2d = (1/n) * np.dot(np.transpose(affordability),(y_predicted - y_true))

            bias_d = np.mean(y_predicted - y_true)
            w1 = w1 - rate * w1d
            w2 = w2 - rate * w2d
            bias = bias - rate * bias_d

            print(f'Epoch:{i},w1:{w1},w2:{w2},bias:{bias},loss:{loss}')
            if loss <= loss_threshold:
                break 
        return w1,w2,bias

customModel = myNN()
customModel.fit(df,df['bought_insurance'] , epochs = 8000, loss_thresold = 0.4631)

print(customModel.predict(df))
print(pd.__version__)