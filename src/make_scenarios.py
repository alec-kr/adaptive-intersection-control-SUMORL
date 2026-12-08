import xml.etree.ElementTree as ET
from project_paths import DEFAULT_BASE_ROUTE, ROUTES_DIR, requireExampleFiles

# low/medium/high traffic levels..same route mix
scenarios = {
    'low': 0.40,
    'medium': 0.70,
    'high': 1.00,  # 100% of base traffic flow
}

simSeconds = 3600 # one hour 

def buildScenario(name, scale):
    tree = ET.parse(DEFAULT_BASE_ROUTE) # read original SUMO route xml file
    root = tree.getroot() # get root element of xml

    for element in list(root): 
        if element.tag != 'flow':
            continue # leave non-flow elements unchanged (vehicle stream)

        # only use first traffic demand block from example file and get starting time of this flow
        begin = float(element.get('begin', '0'))
        if begin != 0:
            root.remove(element) # remove flows from later demand blocks
            continue

        element.set('begin', '0') # start all retained flows at time 0
        element.set('end', str(simSeconds)) # keep same traffic demand for whole episode

        baseFlow = float(element.get('vehsPerHour', '0')) # get original hourly flow rate
        newFlow = max(1, round(baseFlow * scale)) # scale flow and keep at least 1 vehicle per hour
        element.set('vehsPerHour', str(newFlow)) # update hourly flow in xml

    ROUTES_DIR.mkdir(parents=True, exist_ok=True)
    outputFile = ROUTES_DIR / f'{name}.rou.xml' # output route file for this traffic level

    # try making xml easier to read for debug. or skip if error.
    try:
        ET.indent(tree, space='    ')
    except AttributeError:
        pass # continue if xml indent not supported

    tree.write(outputFile, encoding='utf-8', xml_declaration=True) # write updated route xml file
    return outputFile

def main():
    requireExampleFiles() # check all base files before generating routes

    print('Base route file:', DEFAULT_BASE_ROUTE)

    for name, scale in scenarios.items(): # generate one route file for each traffic level
        outputFile = buildScenario(name, scale)
        print(f'Created {name} traffic ({scale:.0%} of base demand): {outputFile}')

if __name__ == '__main__':
    main()
