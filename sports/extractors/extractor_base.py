from abc import ABC, abstractmethod

class BaseExtractor(ABC):
    @abstractmethod
    def extract(self, news_text: str):
        pass

    @property
    def name(self):
        return self.__class__.__name__
