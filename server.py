import json
import numpy as np
import geopandas as gpd
import networkx as nx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from shapely.geometry import Point, LineString, MultiLineString
from shapely.affinity import rotate

# ==========================================
# 1. OPPSETT AV FASTAPI OG DATAINNLASTING
# ==========================================
app = FastAPI(title="Norsjø Golf - Ruteplanlegger API")


tillatte_domener = [
    "https://romnesmoreller.no",
    "https://www.romnesmoreller.no",
    "http://romnesmoreller.no",
    "http://www.romnesmoreller.no",
    "http://localhost:5500", 
    "http://127.0.0.1:5500"
]


# Tillat at nettsiden din kommuniserer med denne serveren
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LAST INN KARTDATA (Gjøres kun én gang når serveren starter) ---
print("Laster inn kartdata...")

source_folder = "."

try:
    soner = gpd.read_file(f"{source_folder}/nye_soner_fil.gpkg")
    ruter = gpd.read_file(f"{source_folder}/veier_fil.gpkg")
    hull = gpd.read_file(f"{source_folder}/golfhull_fil.gpkg")

    # Klargjør data
    soner["type"] = soner["type"].str.lower().str.strip()
    hull["hull_nr"] = hull["hull_nr"].astype(int)

    if soner.crs != ruter.crs:
        ruter = ruter.to_crs(soner.crs)
    if soner.crs != hull.crs:
        hull = hull.to_crs(soner.crs)
        
    print("✅ Kartdata lastet inn suksessfullt!")
except Exception as e:
    print(f"❌ FEIL VED INNLASTING AV DATA: {e}")
    

# ==========================================
# 2. MATEMATIKK OG LOGIKK
# ==========================================
KLIPPE_SETTINGS = {
    "strip_bredde": 6.0,
    "klippehastighet_ms": 1.67,   # ca 6 km/t
    "transport_hastighet_ms": 4.16, # ca 15 km/t
    "tid_per_sving_sek": 5.0
}

# ----------------------------------
# Bytt ut den gamle beregn_tidsbruk med denne:
def beregn_tidsbruk(klippe_distanse, transport_distanse, antall_svinger, klippe_ms, transport_ms, sving_sek):
    tid_klipping = klippe_distanse / klippe_ms if klippe_ms > 0 else 0
    tid_transport = transport_distanse / transport_ms if transport_ms > 0 else 0
    tid_svinger = antall_svinger * sving_sek
    return (tid_klipping + tid_transport + tid_svinger) / 60.0 
# ----------------------------------

def vinkel_optimalisert_boustrophedon(polygon, bredde):
    if polygon.is_empty or polygon.area < 1:
        return MultiLineString(), 0

    mbr = polygon.minimum_rotated_rectangle
    coords = list(mbr.exterior.coords)
    max_len, best_angle = 0, 0
    
    for i in range(len(coords) - 1):
        p1, p2 = coords[i], coords[i+1]
        length = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length > max_len:
            max_len = length
            best_angle = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))

    centroid = polygon.centroid
    rotert_poly = rotate(polygon, -best_angle, origin=centroid)

    minx, miny, maxx, maxy = rotert_poly.bounds
    y = miny + bredde / 2
    linjer = []
    retning = 1
    
    while y < maxy:
        scan_linje = LineString([(minx - 10, y), (maxx + 10, y)])
        klippet = rotert_poly.intersection(scan_linje)
        
        if not klippet.is_empty:
            # Sikker håndtering av ulike geometrityper
            if klippet.geom_type == "LineString":
                geoms = [klippet]
            else:
                # Henter ut alle delene hvis det er en MultiLineString eller GeometryCollection
                geoms = getattr(klippet, 'geoms', []) 
                
            for g in geoms:
                # SIKKERHETSSJEKKEN: Pass på at det faktisk ER en linje, og at den har mer enn 1 punkt!
                if g.geom_type == "LineString" and len(g.coords) > 1:
                    koordinater = list(g.coords)
                    if retning == -1: koordinater = koordinater[::-1]
                    linjer.append(LineString(koordinater))
                    
        y += bredde
        retning *= -1

    antall_svinger = max(0, len(linjer) - 1)
    if not linjer: return MultiLineString(), 0
    return rotate(MultiLineString(linjer), best_angle, origin=centroid), antall_svinger

def spiral_kontur_klipping(polygon, bredde):
    if polygon.is_empty or polygon.area < 1:
        return MultiLineString(), 0
    ringer = []
    gjeldende_poly = polygon
    while not gjeldende_poly.is_empty and gjeldende_poly.area > 0.1:
        if gjeldende_poly.geom_type == 'Polygon':
            ringer.append(gjeldende_poly.exterior)
            for interior in gjeldende_poly.interiors: ringer.append(interior)
        elif gjeldende_poly.geom_type == 'MultiPolygon':
            for p in gjeldende_poly.geoms:
                ringer.append(p.exterior)
                for interior in p.interiors: ringer.append(interior)
        gjeldende_poly = gjeldende_poly.buffer(-bredde)
    if not ringer: return MultiLineString(), 0
    return MultiLineString(ringer), 0

def bygg_ruting_nettverk(klippbart_gdf, ruter_gdf, alle_soner_gdf):
    G = nx.Graph()
    vei_noder = [] 

    # 1. Legg til Veier 
    if not ruter_gdf.empty:
        for linje in ruter_gdf.geometry:
            if linje.geom_type in ['LineString', 'MultiLineString']:
                geoms = [linje] if linje.geom_type == 'LineString' else linje.geoms
                for del_linje in geoms:
                    coords = list(del_linje.coords)
                    for i in range(len(coords) - 1):
                        dist = Point(coords[i]).distance(Point(coords[i+1]))
                        G.add_edge(coords[i], coords[i+1], weight=dist * 1.0)
                        vei_noder.extend([coords[i], coords[i+1]])

    # 2. Legg til Trygt Gress
    trygge_typer = ["tee", "green", "fairway", "fairway_klipt", "rough"]
    trygge_soner = alle_soner_gdf[alle_soner_gdf["type"].isin(trygge_typer)]

    for poly in trygge_soner.geometry:
        poly_enkel = poly.simplify(0.5)
        linjer = [poly_enkel.exterior] + list(poly_enkel.interiors) if poly_enkel.geom_type == 'Polygon' else []
        if poly_enkel.geom_type == 'MultiPolygon':
            for p in poly_enkel.geoms:
                linjer.append(p.exterior)
                linjer.extend(list(p.interiors))

        for linje in linjer:
            if not linje: continue
            coords = list(linje.coords)[::2]
            if coords[-1] != list(linje.coords)[-1]: coords.append(list(linje.coords)[-1])
            for i in range(len(coords) - 1):
                dist = Point(coords[i]).distance(Point(coords[i+1]))
                G.add_edge(coords[i], coords[i+1], weight=dist * 2.5)

    # 3. KOBLE SAMMEN ISOLERTE ØYER
    komponenter = list(nx.connected_components(G))
    while len(komponenter) > 1:
        oy1 = list(komponenter[0])
        oy2 = list(komponenter[1])
        min_dist = float('inf')
        beste_par = (oy1[0], oy2[0])

        for n1 in oy1[::max(1, len(oy1)//50)]:
            for n2 in oy2[::max(1, len(oy2)//50)]:
                d = Point(n1).distance(Point(n2))
                if d < min_dist:
                    min_dist, beste_par = d, (n1, n2)

        G.add_edge(beste_par[0], beste_par[1], weight=min_dist * 10.0)
        komponenter = list(nx.connected_components(G))

    # 4. EKTE PORT-METODE (Ditt forslag - INGEN sentrum!)
    poly_noder = []
    for poly in klippbart_gdf.geometry:
        gates = []
        geoms = [poly] if poly.geom_type == 'Polygon' else poly.geoms
        
        for geom in geoms:
            boundary = geom.exterior
            # Sett en port hver 10. meter langs kanten
            for distance in range(0, int(boundary.length), 10):
                edge_point = boundary.interpolate(distance)
                edge_coords = (edge_point.x, edge_point.y)
                gates.append(edge_coords)
                G.add_node(edge_coords)

                # Koble porten til den aller nærmeste veien
                if vei_noder:
                    nearest_vei = min(vei_noder, key=lambda n: Point(edge_coords).distance(Point(n)))
                    dist_to_vei = Point(edge_coords).distance(Point(nearest_vei))
                    G.add_edge(edge_coords, nearest_vei, weight=dist_to_vei)
                    
        if not gates: # Sikkerhetsnett for mikroskopiske polygoner
            rep = poly.representative_point()
            gates.append((rep.x, rep.y))
            G.add_node((rep.x, rep.y))

        # Vi gir nå rutemotoren en LISTE med alle porter, ikke bare ett punkt.
        poly_noder.append(gates) 

    return G, poly_noder

def networkx_nearest_neighbour(start_node_coord, polygon_noder_gates, G):
    remaining = list(range(len(polygon_noder_gates)))
    order = []
    total_transit_lengde = 0
    last_node = start_node_coord
    
    transit_linjer = []
    
    while remaining:
        min_dist = float('inf')
        nearest_idx = None
        best_gate = None
        
        for curr_idx in remaining:
            gates = polygon_noder_gates[curr_idx]
            
            # --- NYTT: OPTIMALISERING (Luftlinje-trikset) ---
            # 1. Sorter alle dørene til dette hullet basert på LUFTLINJE (som er superrask matte)
            gates.sort(key=lambda g: Point(last_node).distance(Point(g)))
            
            # 2. Ta bare de 3 dørene som ser nærmest ut i luftlinje
            topp_kandidater = gates[:3] 
            
            for gate in topp_kandidater:
                try: 
                    # 3. KUN kjør det tunge, nøyaktige veisøket på disse 3 kandidatene
                    dist = nx.shortest_path_length(G, source=last_node, target=gate, weight='weight')
                except nx.NetworkXNoPath: 
                    dist = Point(last_node).distance(Point(gate))
                    
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = curr_idx
                    best_gate = gate
                    
        # Nå som vi har funnet vinneren på tvers av alle hull, henter vi selve streken
        try:
            best_path = nx.shortest_path(G, source=last_node, target=best_gate, weight='weight')
        except nx.NetworkXNoPath:
            best_path = [last_node, best_gate]
            
        order.append(nearest_idx)
        remaining.remove(nearest_idx)
        total_transit_lengde += min_dist
        
        last_node = best_gate 
        
        if best_path and len(best_path) > 1:
            transit_linjer.append(LineString(best_path))
        
    # Turen hjem til garasjen
    try: 
        dist_hjem = nx.shortest_path_length(G, source=last_node, target=start_node_coord, weight='weight')
        path_hjem = nx.shortest_path(G, source=last_node, target=start_node_coord, weight='weight')
    except nx.NetworkXNoPath: 
        dist_hjem = Point(last_node).distance(Point(start_node_coord))
        path_hjem = [last_node, start_node_coord]
        
    total_transit_lengde += dist_hjem
    if len(path_hjem) > 1:
        transit_linjer.append(LineString(path_hjem))
        
    return order, total_transit_lengde, MultiLineString(transit_linjer) if transit_linjer else MultiLineString()

def generer_dagsplan(valgte_hull, valgte_typer, garasje_coord, metode, bredde, fart_klipp_kmt, fart_transport_kmt, sving_tid):
    soner_fikset = soner.copy()
    soner_fikset["geometry"] = soner_fikset.geometry.buffer(0)
    klippbart_rå = soner_fikset[soner_fikset["type"].isin(valgte_typer)].copy()
    
    # 1. Regn om km/t til meter per sekund for matten
    klippe_ms = fart_klipp_kmt / 3.6
    transport_ms = fart_transport_kmt / 3.6
    
    # Returner TRE Nones for å unngå krasj ved tomt resultat
    if klippbart_rå.empty: return None, None, None
        
    klippbart_rå["klem"] = 1 
    samlet = klippbart_rå.dissolve(by="klem")
    klippbart = samlet.explode(index_parts=False).reset_index(drop=True)
    klippbart = klippbart[klippbart.geometry.area > 30.0].reset_index(drop=True)

    klippbart = gpd.sjoin_nearest(klippbart, hull[["hull_nr", "geometry"]], how="left").drop(columns="index_right")
    klippbart["type"] = "klippesone"
    
    if valgte_hull != "alle":
        klippbart = klippbart[klippbart["hull_nr"].isin(valgte_hull)]
    if klippbart.empty: return None, None, None
        
    klippbart = klippbart.reset_index(drop=True) 
    
    graf, poly_noder = bygg_ruting_nettverk(klippbart, ruter, soner_fikset)
    
    graf.add_node(garasje_coord)
    lovlige_veinoder = [n for n in list(graf.nodes) if n != garasje_coord]
    if lovlige_veinoder:
        lovlige_veinoder.sort(key=lambda n: Point(garasje_coord).distance(Point(n)))
        for nærmeste_vei in lovlige_veinoder[:3]:
            graf.add_edge(garasje_coord, nærmeste_vei, weight=Point(garasje_coord).distance(Point(nærmeste_vei)))
                
    rekkefølge, transport_distanse, transport_geom = networkx_nearest_neighbour(garasje_coord, poly_noder, graf)    
    
    total_klippe_distanse, total_svinger = 0, 0
    alle_ruter_data = []
    polygoner = klippbart.geometry.tolist()
    
    for idx in rekkefølge:
        poly = polygoner[idx]
        
        # 2. BRUKER DEN NYE 'bredde' VARIABELEN FRA NETTSIDEN HER!
        if metode == "boustrophedon": rute, svinger = vinkel_optimalisert_boustrophedon(poly, bredde)
        elif metode == "spiral": rute, svinger = spiral_kontur_klipping(poly, bredde)
        else: rute, svinger = None, 0
            
        if rute and not rute.is_empty:
            total_klippe_distanse += rute.length
            total_svinger += svinger
            alle_ruter_data.append({"geometry": rute})
            
    # 3. SENDER DE NYE FART- OG SVINGVARIABLENE TIL TIDSBEREGNINGEN!
    estimert_tid_min = beregn_tidsbruk(total_klippe_distanse, transport_distanse, total_svinger, klippe_ms, transport_ms, sving_tid)
    
    # --- NYTT: REGN UT EKSAKT AREAL SOM KLIPPES ---
    areal_klippes_m2 = klippbart.geometry.area.sum() if not klippbart.empty else 0
    areal_klippes_daa = areal_klippes_m2 / 1000.0
    
    ruter_gdf = gpd.GeoDataFrame(alle_ruter_data, crs=soner.crs) if alle_ruter_data else gpd.GeoDataFrame()
        
    # --- NYTT: LEGG TIL AREALET I KPI-ORDBOKEN ---
    kpi_dict = {
        "klippe_distanse_km": total_klippe_distanse / 1000,
        "transport_distanse_km": transport_distanse / 1000,
        "svinger": total_svinger,
        "tid_minutter": estimert_tid_min,
        "tid_timer": estimert_tid_min / 60,
        "klippe_areal_daa": areal_klippes_daa # Legges ved her!
    }
    
    transport_gdf = gpd.GeoDataFrame([{"geometry": transport_geom}], crs=soner.crs) if not transport_geom.is_empty else gpd.GeoDataFrame()
    
    return ruter_gdf, transport_gdf, kpi_dict
# ==========================================
# 3. API ENDEPUNKTET (Det nettsiden snakker med)
# ==========================================
class RuteBestilling(BaseModel):
    valgte_hull: str
    valgte_typer: list[str]
    metode: str
    bredde: float          # NY!
    fart_klipp: float      # NY!
    fart_transport: float  # NY!
    sving_tid: float       # NY!

@app.post("/api/beregn-rute")
def api_beregn_rute(bestilling: RuteBestilling):
    print(f"Mottok bestilling: {bestilling}")
    
    # 1. Tolk valgte hull
    if bestilling.valgte_hull.strip().lower() == "alle":
        hull_liste = "alle"
    else:
        try:
            hull_liste = [int(x.strip()) for x in bestilling.valgte_hull.split(",")]
        except ValueError:
            raise HTTPException(status_code=400, detail="Ugyldig format på hull. Bruk 'alle' eller kommadelt liste (f.eks '1, 2, 3').")

    # 2. Gjør om Garasjens GPS-koordinater til ditt kart-format (UTM)
    lat, lon = 59.302796, 9.264202
    garasje_gps = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326")
    garasje_prosjektert = garasje_gps.to_crs(soner.crs)
    garasje_punkt = (garasje_prosjektert.x[0], garasje_prosjektert.y[0])

    # Kjør rute-motoren med de nye dynamiske variablene!
    ruter_resultat, transport_resultat, kpi = generer_dagsplan(
        valgte_hull=hull_liste,
        valgte_typer=bestilling.valgte_typer,
        garasje_coord=garasje_punkt,
        metode=bestilling.metode,
        bredde=bestilling.bredde,
        fart_klipp_kmt=bestilling.fart_klipp,
        fart_transport_kmt=bestilling.fart_transport,
        sving_tid=bestilling.sving_tid
    )

    if ruter_resultat is None or ruter_resultat.empty:
        raise HTTPException(status_code=404, detail="Ingen rute funnet for disse valgene.")

    # 4. Gjør om resultatet til web-format (GPS WGS84)
    ruter_wgs84 = ruter_resultat.to_crs("EPSG:4326")
    geojson_data = json.loads(ruter_wgs84.to_json())
    
    # Konverter også transportruten
    geojson_transport = None
    if transport_resultat is not None and not transport_resultat.empty:
        transport_wgs84 = transport_resultat.to_crs("EPSG:4326")
        geojson_transport = json.loads(transport_wgs84.to_json())

    # 5. Send alt tilbake til nettsiden
    return {
        "rute": geojson_data,
        "transport": geojson_transport, # Ny pakke medfølger!
        "kpi": kpi
    }
    
@app.get("/api/kartdata")
def api_hent_kartdata():
    # 1. Konverter til WGS84 for visning på kartet
    soner_wgs84 = soner.to_crs("EPSG:4326")
    hull_wgs84 = hull.to_crs("EPSG:4326")
    
    # 2. Beregn arealer per type (bruker original CRS for nøyaktighet i meter)
    # Vi lager en ordbok: {"fairway": 45000.0, "bunker": 1200.5, ...}
    areal_oversikt = {}
    
    # Grupperer etter 'type' og summerer arealet
    stats = soner.groupby("type")["geometry"].apply(lambda g: g.area.sum())
    
    for gress_type, areal in stats.items():
        areal_oversikt[gress_type] = float(areal)
        
    return {
        "soner": json.loads(soner_wgs84.to_json()),
        "hull": json.loads(hull_wgs84.to_json()),
        "areal_stats": areal_oversikt  # Den nye data-pakken!
    }
