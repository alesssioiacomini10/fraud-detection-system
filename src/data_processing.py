import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from src.config import DATA_PATH, TEST_SIZE, RANDOM_SEED

def load_and_clean_data():
    # Load data
    df = pd.read_csv(DATA_PATH)
    
    # Initialize the Scaler
    scaler = StandardScaler()
    
    # Scale 'Amount'
    # .values converts it to a list of numbers
    # .reshape(-1, 1) stacks them into a column
    df['Scaled_Amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    
    # Scale 'Time'
    df['Scaled_Time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))
    
    # Remove original columns (we don't need them anymore)
    df.drop(['Time', 'Amount'], axis=1, inplace=True)
    
    # Split into Features (X) and Target (y)
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    return X, y

def get_train_test_data():
    X, y = load_and_clean_data()
    
    # Split into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_SEED, 
        stratify=y 
    )
    
    return X_train, X_test, y_train, y_test