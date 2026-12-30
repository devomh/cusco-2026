# Licences of the data and models

The code (`pipeline/`, `web/src/`, `web/scripts/`) is under the MIT licence in `LICENSE`. The files in `data/` and `web/public/world/` are made from other people's open data and keep those terms:

| Source | Used for | Terms |
|---|---|---|
| © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | streets, buildings, squares | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| Microsoft building footprints, via [Overture Maps](https://overturemaps.org) | buildings missing from OpenStreetMap | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| Google Open Buildings and Open Buildings 2.5D Temporal | more footprints, building heights | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| ["Catedral del Cusco"](https://sketchfab.com/3d-models/catedral-del-cusco-e5b3043994e648a2a7b49fdd37de74ce) by Industrial-Drones, Julio Durand | Cathedral (cropped, simplified, front and towers redrawn in the scan's places and colours), its terrace (measured) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Copernicus DEM, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved | terrain | free use with this notice |
| GEDTM30 by OpenGeoHub | terrain | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| AW3D30: original data supplied by JAXA's AW3D, © JAXA | terrain | [JAXA terms](https://earth.jaxa.jp/en/data/policy/): free with credit; tell JAXA before commercial use |
| NASADEM, NASA | terrain | free of restrictions |
| Contains modified Copernicus Sentinel-2 data 2025 | colours of the hills | free use with this notice |
| [Poly Haven](https://polyhaven.com) | materials and sky | CC0 |
| Municipalidad del Cusco, report on the Plaza de Armas | measurements in `data/survey.json` (figures only) | facts read from the drawings; the report is not included |

The databases derived from OpenStreetMap and the Microsoft footprints (`data/buildings.json`, `data/raw/osm.json`, `data/raw/extra_footprints.json`, `web/public/world/world.json`) are therefore offered under the ODbL 1.0. The other models are offered under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with the credits above.

Photographs named in `pipeline/fronts/` and `pipeline/cathedral.py` and `pipeline/towers.py` were only looked at. None is included.
