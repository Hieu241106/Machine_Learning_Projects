from sklearn.tree import DecisionTreeRegressor

def build_model(random_state=42):
    return DecisionTreeRegressor(max_depth=5, random_state=random_state)
