from . import data_configs as dc
from pickle import load, dump
from os import remove
from os.path import exists

def loadCache(fileName, check_exists=True):
    file_path = dc.outputFolders()['pickles'] + '\\' + fileName
    if not file_path.endswith('.pkl'):
        file_path += '.pkl'
        
    # this is a new argument, there shouldn't be a case this is
    # needed. Remove in future
    if check_exists:
        if exists(file_path):
            return load(open(file_path,'rb'))
        else:
            print(f"Pickle file not found: {file_path}")
            return None
    else:
        return load(open(file_path,'rb'))


def saveCache(varToSave, fileName):
    
    if not fileName.endswith('.pkl'):
        fileName += '.pkl'
    dump(varToSave, open(dc.outputFolders()['pickles'] + '\\' + fileName,'wb'))

def deleteCache(fileName):
    filePath = dc.outputFolders()['pickles'] + '\\' + fileName
    # add .pkl to the file name
    if not filePath.endswith('.pkl'):
        filePath += '.pkl'
    if exists(filePath):
        remove(filePath)

def loadOnlyExps(experimentes):
    #modelsIn = loadCache('dataModels')
    models = []
    #for mod in modelsIn:
    #    if mod['experimentID'] in experimentes:
    #        models.append(mod)
        
    for exp in experimentes:
        models.append(loadCache('dataModel_' + exp))
    return models