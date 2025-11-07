import pandas as pd

class Databox:
    def __init__(self,
                 filepaths: list):
        self.filepaths = filepaths
        self.original_data = self.install_data()

    def install_data(self,
                     *args,
                     selective: bool = False):
        if selective:
            return pd.concat([pd.read_csv(filepath).fillna(0) for filepath in self.filepaths if self.filepaths.index(filepath) in args[0]])
        else:
            return pd.concat([pd.read_csv(filepath).fillna(0) for filepath in self.filepaths])
    
    def uninstall_data(self):
        self.original_data = []

    def extract_partial_data(self,
                             row: list = None,
                             column: list = None,
                             update: bool = True):
        partial_data = self.original_data
        if row is not None:
            partial_data = partial_data.iloc[row, :]
        if column is not None:
            partial_data = partial_data.iloc[:, column]
        if update:
            self.original_data = partial_data
        return partial_data
    
    def slice_data(self,
                   slice_at: int,
                   retain: str = 'right',
                   update: bool = True):
        if retain.lower() == 'up':
            sliced_data = self.original_data.iloc[:slice_at, :]
        elif retain.lower() == 'down':
            sliced_data = self.original_data.iloc[slice_at:, :]
        elif retain.lower() == 'right':
            sliced_data = self.original_data.iloc[:, :slice_at]
        elif retain.lower() == 'left':
            sliced_data = self.original_data.iloc[:, slice_at:]
        else:
            raise ValueError(f"retain = {retain} is not allowed. Choose from ['up', 'down', 'right', 'left'].")
        if update:
            self.original_data = sliced_data
        return sliced_data
    
    def get_features(self,
                     slice_at: int = -1):
        features = self.slice_data(slice_at=slice_at,
                                   retain='right',
                                   update=False).values
        return features
    
    def get_labels(self,
                   slice_at: int = -1):
        labels = self.slice_data(slice_at=slice_at,
                                 retain='left',
                                 update=False).values
        return labels
    
    def get_features_labels(self,
                            slice_at: int = -1):
        return self.get_features(slice_at=slice_at), self.get_labels(slice_at=slice_at)
