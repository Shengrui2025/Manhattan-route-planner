import os
import json
import re
import math
from dotenv import load_dotenv
from openai import OpenAI
import googlemaps
from googlemaps import convert
import folium

# 1. Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")
if not OPENAI_API_KEY or not GOOGLE_MAPS_API_KEY:
    raise ValueError("Please set OPENAI_API_KEY and GOOGLE_MAPS_API_KEY in your .env file")

# 2. Initialize API clients
client = OpenAI(api_key=OPENAI_API_KEY)
gmaps = googlemaps.Client(key=GOOGLE_MAPS_API_KEY)

# 3. Haversine distance helper
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000  # Earth radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

# 4. Parse user requests via OpenAI
def parse_user_request(text: str) -> list:
    messages = [
        {"role": "system", "content": (
            "You are an assistant that parses travel requests. "
            "Given user input listing activities or places, output a JSON array of place types."
        )},
        {"role": "user", "content": f"Parse the following request into a JSON array of place types:\n\n{text}"}
    ]
    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages,
        temperature=0
    )
    raw = resp.choices[0].message.content.strip()
    # strip markdown fences if present
    match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw, re.DOTALL)
    if match:
        raw = match.group(1)
    raw = raw.strip('`\n ')
    return json.loads(raw)

# 5. Main workflow
def main():
    # 5.1 Input categories
    user_req = input("Any places you’d like to go (e.g., bubble tea, museum, shopping): ").strip()
    place_types = parse_user_request(user_req)
    print("Parsed place types:", place_types)

    # 5.2 Setup map and bounds (Manhattan approx.)
    center = (40.7831, -73.9712)
    radius = 15000
    min_lat, max_lat = 40.679548, 40.882214
    min_lng, max_lng = -74.047285, -73.906158
    m = folium.Map(location=center, zoom_start=12)

    # 5.3 Fetch & filter POIs (rating>=4.0 + within bounds)
    palette = ["red","blue","green","purple","orange","cadetblue"]
    poi_data = {}
    for i, pt in enumerate(place_types):
        poi_data[pt] = []
        color = palette[i % len(palette)]
        results = gmaps.places_nearby(location=center, radius=radius, keyword=pt)
        for place in results.get("results", []):
            rating = place.get("rating")
            lat = place["geometry"]["location"]["lat"]
            lng = place["geometry"]["location"]["lng"]
            if rating is None or rating < 4.0:
                continue
            if not (min_lat <= lat <= max_lat and min_lng <= lng <= max_lng):
                continue
            poi_data[pt].append({
                'name': place['name'], 'lat': lat, 'lng': lng,
                'rating': rating,
                'popup': f"{place['name']}<br>Rating: {rating:.1f}",
                'color': color
            })
        fg = folium.FeatureGroup(name=pt)
        for p in poi_data[pt]:
            folium.Marker(
                location=(p['lat'], p['lng']),
                popup=p['popup'],
                icon=folium.Icon(color=p['color'], icon='info-sign')
            ).add_to(fg)
        fg.add_to(m)

    # 5.4 Landmarks grouped by region (A=Lower, B=Mid, C=Upper Manhattan)
    lower = [
        "Chinatown, Manhattan", "Brooklyn Bridge",
        "Manhattan Bridge", "Ground Zero, New York",
        "New York Stock Exchange"
    ]
    mid = [
        "United Nations Headquarters, New York", "Grand Central Terminal",
        "Times Square, New York", "Rockefeller Center, New York",
        "Bryant Park, New York", "St. Patrick's Cathedral, New York"
    ]
    upper = [
        "Metropolitan Museum of Art", "American Museum of Natural History",
        "Columbia University, New York", "Fifth Avenue, New York",
        "High Line, New York", "High Line Park"
    ]
    regions = {"A": lower, "B": mid, "C": upper}
    print("Select landmarks by code (A=Lower, B=Mid, C=Upper):")
    for code, group in regions.items():
        print(f"{code}:")
        for idx, name in enumerate(group, 1):
            print(f"  {code}{idx}. {name}")
    choice = input("Enter landmark codes (e.g. A1,B2,C3): ").split(',')
    selected_coords = []
    for ch in choice:
        ch = ch.strip().upper()
        if len(ch) < 2: continue
        code, num = ch[0], ch[1:]
        if code in regions:
            idx = int(num) - 1
            if 0 <= idx < len(regions[code]):
                nm = regions[code][idx]
                geo = gmaps.geocode(nm)
                if geo:
                    loc = geo[0]['geometry']['location']
                    pair = (loc['lat'], loc['lng'])
                    selected_coords.append(pair)
                    folium.Marker(
                        location=pair,
                        popup=f"Landmark: {nm}",
                        icon=folium.Icon(color='darkpurple', icon='flag')
                    ).add_to(m)
    # fallback default
    if not selected_coords:
        nm = lower[0]
        loc = gmaps.geocode(nm)[0]['geometry']['location']
        selected_coords = [(loc['lat'], loc['lng'])]
        folium.Marker(
            location=selected_coords[0],
            popup=f"Landmark: {nm}",
            icon=folium.Icon(color='darkpurple', icon='flag')
        ).add_to(m)

    # 5.5 Pick highest-rated POI per category
    selected_pois = []
    for pt in place_types:
        if poi_data[pt]:
            best = max(poi_data[pt], key=lambda x: x['rating'])
            coord = (best['lat'], best['lng'])
            selected_pois.append(coord)
            folium.Marker(
                location=coord,
                popup=best['popup'],
                icon=folium.Icon(color='cadetblue', icon='star')
            ).add_to(m)

    # 5.6 Build & filter stops: drop POIs if walking >40 min
    raw_stops = selected_coords + selected_pois + (selected_coords[1:] if len(selected_coords)>1 else [])
    stops = []
    for idx, pt in enumerate(raw_stops):
        if idx == 0:
            stops.append(pt)
            continue
        prev = stops[-1]
        walk = gmaps.directions(prev, pt, mode='walking')
        skip = False
        if walk and walk[0]['legs']:
            dur = walk[0]['legs'][0]['duration']['value']
            if pt in selected_pois and dur > 40 * 60:
                print(f"Skipping POI at {pt}, walking time {dur//60} min >40")
                skip = True
        if not skip:
            stops.append(pt)
    print("Filtered route stops:", stops)

    # 5.7 Segment-by-segment travel mode (walk ≤20min else transit)
    total_sec = 0
    for i in range(len(stops)-1):
        a, b = stops[i], stops[i+1]
        resp = gmaps.directions(a, b, mode='walking')
        if not resp:
            continue
        leg = resp[0]['legs'][0]
        dur = leg['duration']['value']
        if dur > 20*60:
            resp = gmaps.directions(a, b, mode='transit')
            leg = resp[0]['legs'][0]
            style = {'color':'purple','dash_array':'5,10','weight':4,'opacity':0.7}
        else:
            style = {'color':'blue','weight':5,'opacity':0.7}
        seg = [(p['lat'],p['lng']) for p in convert.decode_polyline(resp[0]['overview_polyline']['points'])]
        folium.PolyLine(seg, **style).add_to(m)
        s, e = leg['start_location'], leg['end_location']
        mid = ((s['lat']+e['lat'])/2, (s['lng']+e['lng'])/2)
        info = f"Leg {i+1}: {leg['duration']['text']}, {leg['distance']['text']}"
        folium.Marker(
            location=mid,
            icon=folium.DivIcon(html=(
                f'<div style="background:white;padding:6px;border:1px solid gray;'
                f'border-radius:4px;font-size:12px;width:140px;text-align:center;">{info}</div>'
            ))
        ).add_to(m)
        total_sec += leg['duration']['value']

    # 5.8 Total time marker
    total_min = total_sec // 60
    if stops:
        last_seg = seg
        mid = last_seg[len(last_seg)//2]
        folium.Marker(
            location=mid,
            icon=folium.DivIcon(html=(
                f'<div style="background:white;padding:6px;border:1px solid gray;'
                f'border-radius:4px;font-size:12px;width:140px;text-align:center;">'
                f'Total time: {total_min} min</div>'
            ))
        ).add_to(m)

    # Save
    m.save('map.html')
    print("Map with multi-stop, multi-mode, filtered POIs saved to map.html")


if __name__ == '__main__':
    main()
