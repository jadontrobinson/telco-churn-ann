import pandas as pd, numpy as np, tensorflow as tf
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras import regularizers
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, accuracy_score
import tensorflow as tf 

CSV = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(CSV)
df = df.drop(columns=["customerID"], errors="ignore")
df.columns = df.columns.str.strip()
#makes totalcharges numeric (instead of object)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

#everything but churn (target) is features X
X = df.drop(columns=["Churn"])
#makes churn into lower case, then into a numeric value of 1s and 0s 
df["Churn"] = df["Churn"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).astype(int)
#y becomes target
y = df["Churn"]

#70% train, 30% hold temp, stratify allows ratio of target values to be fairly assessed
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
#temp feature is split into 15% validation (to check as we test) and 15% to officially test 
X_val,   X_test, y_val,   y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

#list of numeric columns
num_cols = X_train.select_dtypes(include=["int64","float64"]).columns.tolist()
#list of categorical columns
cat_cols = X_train.select_dtypes(include=["object","bool","category"]).columns.tolist()

#standardscaler - used to equal out the values of each column so no overpowering
#onehotencoder turns categories into numbers 1 if yes 0 if no 
pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])

#apply pre pipeline
X_train_p = pre.fit_transform(X_train)
X_val_p   = pre.transform(X_val)
X_test_p  = pre.transform(X_test)

#counts and adds all the ones and zeroes in our target
#then adjusting weight of both classes so they matter equally
pos = np.sum(y_train == 1)
neg = np.sum(y_train == 0)
class_weight = {0: (pos+neg)/(2*neg), 1: (pos+neg)/(2*pos)}

L2 = regularizers.l2(1e-4)

#establishing a models brain basically
# INPUT LAYER
#identifies shape of data , ie columns in the X training features
inputs = tf.keras.Input(shape=(X_train_p.shape[1],))

# 320 block (new + wider)
x = tf.keras.layers.Dense(320, kernel_regularizer=L2)(inputs)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Activation("relu")(x)
x = tf.keras.layers.Dropout(0.20)(x)  # reduced from 0.25 for better AUC

# 160 block (wider than before)
x = tf.keras.layers.Dense(160, kernel_regularizer=L2)(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Activation("relu")(x)
x = tf.keras.layers.Dropout(0.15)(x)  # reduced from 0.20

# 80 block (kept)
x = tf.keras.layers.Dense(80, kernel_regularizer=L2)(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Activation("relu")(x)
x = tf.keras.layers.Dropout(0.10)(x)  # reduced from 0.15

# tiny 32 block (new, helps with calibration before sigmoid)
x = tf.keras.layers.Dense(32, kernel_regularizer=L2)(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Activation("relu")(x)
# no dropout here for best AUC

# OUTPUT LAYER
#final probability created in one neuron
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
model = tf.keras.Model(inputs, outputs)

#sets rules before training is started
loss = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.0)  # smoothing off for best AUC
model.compile(
    #small learning rate shift
    optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=1e-4),
    #loss function, takes difference of model and actual answer
    loss=loss,
    #keeps track of these metrics while training as well
    metrics=[
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ],
    jit_compile=True
)

#if model hasnt improved in 10 epochs, reset
rLR = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_auc", mode="max",
    factor=0.5, patience=4, min_lr=1e-5, verbose=1
)
es = tf.keras.callbacks.EarlyStopping(
    monitor="val_auc", mode="max",
    patience=20, restore_best_weights=True, verbose=1
)

#actual training
history = model.fit(
    X_train_p, y_train,
    #makes sure its not memorizing
    validation_data=(X_val_p, y_val),
    #at most 300 passes
    epochs=300,
    batch_size=1024,  # higher batch size gave best results
    #balances the playing field
    class_weight=class_weight,
    #early stoppage
    callbacks=[es, rLR],
    verbose=1
)

#pulls outputs from final test set
proba = model.predict(X_test_p).ravel()

#converts model output to an official 0 or 1
pred = (proba >= 0.5).astype(int)

print("\n=== ANN (Keras) – Test ===")
print("ROC-AUC:", roc_auc_score(y_test, proba))
print(classification_report(y_test, pred, digits=4))
model.save("ann_telco.keras")
