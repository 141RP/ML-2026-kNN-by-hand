import pandas as pd

#loading df from csv
def loadData(file_name):
    df = pd.read_csv(file_name)
    return df

#creating validation files
def fiveFoldValidation(df):
    """
    Splits the dataframe into 5 folds and saves training/validation CSV files for each fold.
    """
    f1 = df.sample(frac=0.2)
    df2 = df.drop(f1.index)
    f2 = df2.sample(frac=0.25)
    df3 = df2.drop(f2.index)
    f3 = df3.sample(frac=(1/3))
    df4 = df3.drop(f3.index)
    f4 = df4.sample(frac=0.5)
    f5 = df4.drop(f4.index)

    #training sets
    train1 = pd.concat([f2,f3,f4,f5])
    train2 = pd.concat([f1,f3,f4,f5])
    train3 = pd.concat([f1,f2,f4,f5])
    train4 = pd.concat([f1,f2,f3,f5])
    train5 = pd.concat([f1,f2,f3,f4])
    
    #saving files
    train1.to_csv("Data/t1.csv", index = False)
    f1.to_csv("Data/v1.csv", index = False)
    train2.to_csv("Data/t2.csv", index = False)
    f2.to_csv("Data/v2.csv", index = False)
    train3.to_csv("Data/t3.csv", index = False)
    f3.to_csv("Data/v3.csv", index = False)
    train4.to_csv("Data/t4.csv", index = False)
    f4.to_csv("Data/v4.csv", index = False)
    train5.to_csv("Data/t5.csv", index = False)
    f5.to_csv("Data/v5.csv", index = False)

def breakit(df):
    b1 = df.sample(frac=0.2)
    df2 = df.drop(b1.index)
    
    b1.to_csv("Data/s1.csv", index = False)
    df2.to_csv("Data/m1.csv", index = False)
    
    

    
#main
df = loadData(input("Enter data file (Data/wdbc80.csv): "))
breakit(df)