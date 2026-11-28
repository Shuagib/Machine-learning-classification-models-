from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X,Y = load_breast_cancer(return_X_y=True) #X = (569, 30), y = (569,) 
f_x,f_y =make_classification(n_samples=800,n_features =2,
                             n_informative = 2, n_redundant = 0, random_state=42)
# x = (800,2) , y = (800)  #sample i: (xᵢ₁, xᵢ₂) → yᵢ
#Training/test_syntheticaldata
fakex_train, fakex_test, fakey_train, fakey_test = train_test_split(
    f_x, f_y, test_size=0.33, random_state=42, stratify=f_y)
#Validation for synthetical_data
fakex_train, fakex_val, fakey_train, fakey_val = train_test_split(
    fakex_train, fakey_train, test_size=0.2, random_state=42, stratify=fakey_train)
#Training/test_real_data
realx_train, realx_test, realy_train, realy_test = train_test_split(
        X, Y, test_size=0.33, random_state=42,  stratify=Y)
#Training/test_validation
realx_train, realx_val, realy_train, realy_val = train_test_split(
        realx_train, realy_train, test_size=0.2, random_state=42,  stratify=realy_train)



#Normalizing_training
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(realx_train)

X_test_scaled = scaler.transform(realx_test)
#Normalizing_val
X_val_scaled = scaler.transform(realx_val)


