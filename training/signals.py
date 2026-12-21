import signal

class Shutdown:
    def __init__(self):
        self.requested=False
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,self.request)

    def request(self,signum,frame):
        self.requested=True
