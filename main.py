import numpy as np
import pandas as pd

def distance(a,b):
    '''
    turns the given a and b into numpy array of floats (in case they are not already),
    then it will reshape b into 2D array with 1 row to ensure subtraction is done without error
    '''
    A = np.asarray(a, dtype = float)
    B = np.asarray(b, dtype = float).reshape(1, -1)
    dist = np.sqrt(np.sum((A-B)**2, axis=1))
    return dist
    
def makeA(df,col):
    '''
    takes df and drops the given "col" column (which would be the Diagnosis)
    to create numpy array of only features
    '''
    mod_df = df.drop(col,axis=1)
    return mod_df.to_numpy()


def standardize(data):
    '''
    will take df, select only numbers (in case non-numeric values are present),
    then will std by subtracting mean and dividing by standard deviation,
    will then make a copy (so original stays same) and replaces original w/ std
    '''
    # NOTE: Train and test are standardized independently for this assignment - although this is typically not best practice
    num_data = data.select_dtypes(include=np.number)
    standardized = (num_data - num_data.mean()) / num_data.std()
    
    result = data.copy()
    result[num_data.columns] = standardized
    
    return result


#count neighbors function
def count_neighbors(k,sdf):
    '''
    takes sorted df and k value by user,
    loops through first k amount of values,
    counts M vs B and returns M or B depending on which one has greater,
    if there is a tie, it will recursively call itself with one less than previous k value
    - (No explicit base case needed because the problem is binary, so ties will always be resolved before k reaches 0)
    '''
    m_count = 0
    b_count = 0
    for i in range(k):
        if sdf.loc[i].at["Diagnosis"] == "M":
            m_count += 1
        else: 
            b_count += 1
    if (m_count > b_count):
        return "M"
    elif (m_count < b_count):
        return "B"
    else:
        return count_neighbors((k-1),sdf)
    

def main(train, val, k):
    '''
    contains main functionality - will comment all major steps
    '''
    #taking data from csv
    df = pd.read_csv(train)
    testdf = pd.read_csv(val)
    
    #standarizes both train and validation
    df = standardize(df)
    testdf = standardize(testdf)
    
    #finding lengths (taking 1 off for diagnosis column - to be dropped soon)
    m = len(df)
    n = len(df.columns)-1
    testm = len(testdf)
    testn = len(testdf.columns)-1
    
    
    #list of all column names - 
    feature_columns = [col for col in df.columns if col != "Diagnosis"]

    print("m =", m, " n =", n, " --- test m =", testm, " test n =" , testn)
    TP= 0
    TN= 0
    FP= 0
    FN= 0
    
    
    
    #start to iterate through test data
    for i in range(testm):
        
        b = testdf.loc[i, feature_columns].to_numpy()
        A = makeA(df, "Diagnosis")
        dist_array = distance(A,b)
        # now we have numpy array A and array b test points distances
        
        copy_df = df.copy()
        copy_df.insert(0, "dist", dist_array)
        #copy with distances added
        
        sorteddf = copy_df.sort_values("dist")
        sorteddf.reset_index(inplace = True, drop = True)
        #now sorted by distance and indexed properly
       
        ans = count_neighbors(k,sorteddf)
        if ans == testdf.loc[i].at['Diagnosis'] and ans == "M":
            TP = TP+1
        elif ans == testdf.loc[i].at['Diagnosis']:
            TN = TN +1
        elif ans == "M":
            FP = FP+1
        else: FN = FN+1 
        #added correct amount of predictions to each catagory
    
    
    print("TP:",TP)
    print("FP:",FP)
    print("TN:",TN)
    print("FN:",FN)
    print("Errors:", (FP+FN))
    
    Accuracy = (TP+TN)/testm
    print("\nAccuracy:", Accuracy)
    
    #to prevent ZeroDivision errors
    if (TP + FP == 0):
        print("N/A")
    else:
        Precision = TP/(TP+FP)
        print("Precision:", Precision)
    
    if ((TP+FN) == 0):
        print("N/A")
    else:
        Recall = TP/(TP+FN)
        print("Recall:", Recall)
        
    if (((TP+FN) == 0) or ((TP + FP) == 0)):
         print("N/A")
    else:
        F1 = (2 * Precision * Recall)/(Precision + Recall)
        print("F1:", F1)



#data - will iterate through
test_names = ["Data/t1.csv","Data/t2.csv","Data/t3.csv","Data/t4.csv","Data/t5.csv"]
val_names = ["Data/v1.csv","Data/v2.csv","Data/v3.csv","Data/v4.csv","Data/v5.csv"]

k = int(input("Enter a value for K (integer 1-7): "))
for i in range(len(test_names)):
    main(test_names[i], val_names[i], k)
    print('\n\n\n')
    