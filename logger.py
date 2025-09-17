import sys
import os.path

class Logger(object):
    def __init__(self,file_name ="Default.log"):
        self.file_name = file_name

        if os.path.isfile(file_name):
            os.remove(file_name)

        self.terminal = sys.stdout


    def write(self,message):
        self.terminal.write(message)
        with open(self.file_name,"a") as f:
            f.write(message)
 
    def flush(self):
        pass