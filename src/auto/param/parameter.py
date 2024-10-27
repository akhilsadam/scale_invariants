class DefaultParameters:
    def __init__(self):
        pass
    def update(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k, v)
        return self