# This is the Dataset Fetcher for the Fortnite Dataset
#
#




from .Callbacks import Callback, NoCallback # type: ignore

class FortniteDataset:
    import time
    from datetime import datetime as dt, timedelta as td
    from pathlib import Path
    from typing import List, Tuple, Union
    import json
    import requests
    from enum import StrEnum, auto, EnumDict, Enum
    import logging
    import shelve
    import traceback as tb
    from typing import Any
    from pandas import DataFrame as df
    from PIL import Image as PilImage
    from io import BytesIO
    import pandas as pd
    import numpy as np
    import json
    import shutil
    from tqdm.notebook import tqdm
    # Up to 600 requests a minute per key
    # -> 10 requests per second
    # -> I'll cap it at 5 requests per second to be safe

    requests_per_second = 1 # I will cap it at 1 requests per second for the full dataset (there are 10 years of data so ~3650 requests)
    # 917.5kB per 20 requests, so ~45kB per request. 3650 requests = ~ 0.16GB of data STORED (not transferred) in the cache file total.
    # -> without slicing (raw data) it is 325kB per single request, so ~1,2BG of data Stored (~1.2GB of data are transferred regardless of slicing).
    # 0.16GB is small enough to be acceptable for upload to GitHub.

    class Shop(StrEnum):
        # This is a list of all shops that are available to fetch from the API
        fortnite = "fortnite"
        valorant = "valorant"
        marvel_rivals = "marvel-rivals"
        overwatch = "overwatch"
        diablo_4 = "diablo-4"
        rocket_league = "rocket-league" 
        call_of_duty = "call-of-duty"
        rainbow_six_siege = "rainbow-six-siege"
        aniimo = "aniimo"
        apex_legends = "apex-legends"
        arc_raiders = "arc-raiders"
        battlefield_6 = "battlefield-6"
        dead_by_daylight = "dead-by-daylight"
        war_thunder = "war-thunder"
        pubg = "pubg"
        league_of_legends = "league-of-legends"
        teamfight_tactics = "teamfight-tactics"
        path_of_exile_2 = "path-of-exile-2"
        sea_of_thieves = "sea-of-thieves"
        wardogs = "wardogs"
        discord = "discord"
        rust = "rust"
    
    api_endpoint = "https://itemshop.gg/api/v1/"
    last_request = time.time()
    class Endpoint(StrEnum):
        listgames = "games" # Get all available games + currency and other info
        shop = "shop/{game}" # The game's shop as it is on sale now.
        rotations = "rotations" # fingerprint of the current shop rotation (used for caching)

        # Needs KEY
        game_history_index = "history/{game}" # Get all available dates from the API
        game_history = "history/{game}/{date}" # Get the shop for a specific date given in "YYYY-MM-DD" format
        item_history = "items/{game}/{itemKey}" # Get the items history (e.g.: when it was in the shop latest)

    EndpointTemplates: dict[Endpoint, dict] = {
        # This is a list of all endpoints and their interesting fields.
        # All other fields should be stripped from the data via strip_all() to reduce memory.
        # Lists will be automatically expanded to the next level, so don't write [] in the template.
        # Also: last level fields should be set to "" (doesn't matter what, just needs to be a string so the value doesn't become a set)
        # Also Also: No one will read this shit anyway, so I actually don't really know why I am even writing this.
        # Also Also Also: empty string means RETURN ALL
        
        Endpoint.shop: {
            "data": {
                "itemCount": 0,
                "sections": {
                    "title": "",
                    "items": {
                        "itemKey": "",
                        "price": {
                            "amount": 0
                        }

                    }
                }}},
        Endpoint.game_history:{
            "data": {
                "shopDate": "",
                "exact": True,
                "shop":{
                    "itemCount": 0,
                    "sections": {
                        "title": "",
                        "items": {
                            "itemKey": "",
                            "name": "",
                            "type": "",
                            "rarity": {
                                "name": ""
                            },
                            "price": {
                                "amount": 0
                            }
                        }
                    }
                }}},

        Endpoint.listgames:{},
        Endpoint.rotations:{},
        
        Endpoint.game_history_index:{},
        Endpoint.item_history:{}
    }
    shelves = ["cache", "ignored_dates", "image_cache"]

    def __init__(self,
            api_key:str|None = None, # Api key (should Ideally be stored in a file somewhere)
            dataset:str = "fortnite", # game to pull the shop from
            logger:logging.Logger|None = None,
            data_dir:Path = Path("data"),
            recursion_limit:int = 8,
            Online_data:str|None = None
        ):
        """Creates a new dataset fetcher for the Fortnite dataset.
        api_key: str: The API key to use for fetching the dataset.
        dataset: str: The dataset to fetch. """
        if api_key is not None:

            if not api_key.startswith("isg_"):
                try:
                    with open(api_key, "r") as f:
                        api_key = f.read().strip()
                except Exception as e:
                    raise ValueError(f"API key is not valid and could not be read from file {api_key}. Error: {e}")

            
            assert api_key != "" and api_key.startswith("isg_"), "Malformed API key!"

        self.api_key = api_key
        self.dataset = dataset
        assert dataset in self.Shop, f"Invalid dataset! must be one of {self.Shop}. For Shame!"
        if logger is None:
            self.log = self.logging.getLogger(__name__)
        else:
            self.log = logger
        self.last_request = self.time.time()
        self.data_dir = data_dir / self.dataset
        self.recursion_limit = recursion_limit
        if Online_data is not None:
            try:
                with open(Online_data, "r") as f:
                    online_data = f.read().strip()
            except Exception as e:
                raise ValueError(f"Online data is not valid and could not be read from file {Online_data}. Error: {e}")
            for x in self.shelves:
                with self.requests.get(online_data+f"/{x}.shelf.version", stream=True, timeout=60) as response:
                    if response.status_code != 404:
                        response.raise_for_status()
                        local_version, remote_version = None, None
                        if (    not (self.data_dir / f"{x}.shelf.version").exists() or
                                not (self.data_dir / f"{x}.shelf").exists() or
                                ((local_version:=(self.data_dir / f"{x}.shelf.version").read_text().strip()) != (remote_version:=response.text.strip()))
                            ):
                            self.log.warning(f"Online data file provided and shelf version is {"outdated" if local_version != remote_version else "missing"} ({local_version} vs {remote_version}). Downloading new data from shelf...")
                            resp = self.download_shelf(online_data, self.data_dir / f"{x}.shelf")
                            if not resp:
                                raise RuntimeError(f"Failed to download shelf! Please check the online datafile.")
                            (self.data_dir / f"{x}.shelf.version").write_text(response.text.strip())
                    else:
                        self.log.warning(f"Online data file provided, but endpoint returned 404 for shelf version. Skipping shelf {x}.")
                

    
    def download_shelf(self, base_url: str, target: Path) -> bool:
        """Return True if the shelf is ready, False if it isn't available yet."""

        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".shelf.partial")
        url = f"{base_url.rstrip('/')}/{target.name}"

        try:
            # Current layout: one complete file.
            downloaded = False
            with self.requests.get(url, stream=True, timeout=60) as response:
                if response.status_code != 404:
                    response.raise_for_status()
                    with (
                        partial.open("wb") as file,
                        self.tqdm(
                            total=int(response.headers.get("Content-Length", 0)),
                            unit="B",
                            unit_scale=True,
                            desc=f"Downloading {target.name}",
                        ) as pbar,
                    ):
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                file.write(chunk)
                                pbar.update(len(chunk))
                    downloaded = True

            if downloaded:
                partial.replace(target)
                return True

            # Split layout: append consecutive parts until the short final part.
            with partial.open("wb") as file:
                for i in range(11):
                    with self.requests.get(f"{url}.part{i:02d}", stream=True, timeout=60) as response:
                        if response.status_code == 404:
                            return False
                        response.raise_for_status()

                        start = file.tell()
                        self.shutil.copyfileobj(response.raw, file)
                        if file.tell() - start < 60_000_000: # 60 MB chunks
                            break
                else:
                    return False

            partial.replace(target)
            return True
        finally:
            partial.unlink(missing_ok=True)

                
    def make_request(self,
                     subpath:Endpoint,
                     date:dt|None = None,
                     itemkey:str|None = None,
                     template:dict|None = None,
                     _depth:int = 0
        ) -> dict:
        """This function is used to make requests to the Fortnite API.
        It will handle the curl request and return the response as a JSON obj.
        
        subpath: str: The endpoint to call
        date: dt | None: the date (YYYY-MM-DD) to fetch if the endpoint requires it
        itemkey: str | None: the key of the item to fetch if the endpoint requires it (won't be used here)"""
        self.log.debug(f"Making request to {subpath} with date {date}")
        assert subpath in self.Endpoint, f"Invalid subpath! must be one of {self.Endpoint}"
        assert not (subpath == self.Endpoint.game_history and date is None), f"Date must be provided for this endpoint!"
        assert not (subpath == self.Endpoint.item_history and itemkey is None), f"Item key must be provided for this endpoint!"
        assert self.api_key is not None, "API key must be provided to make requests!"
        subrequest = subpath.value.format(game=self.dataset, date=date.strftime("%Y-%m-%d") if date else "", itemKey=itemkey if itemkey else "")

        # Rate limit the requests
        current_time = self.time.time()
        if current_time - self.last_request < 1.0 / self.requests_per_second:  # Rate limit to 5 requests per second
            self.time.sleep(1.0 / self.requests_per_second - (current_time - self.last_request))
        self.last_request = self.time.time()

        response = self.requests.get(f"{self.api_endpoint}{subrequest}", timeout=10,
                                     headers={"Authorization": f"Bearer {self.api_key}"})
        if response.status_code not in (200, 429):
            self.log.error(f"Failed to fetch data from {subrequest}. Status code: {response.status_code}. Response: {response.text}")
            raise self.requests.RequestException("Failed to fetch data from API.")
        elif response.status_code == 429:
            if _depth >= self.recursion_limit:
                self.log.error(f"Recursion limit reached while fetching data from {subrequest}. Status code: {response.status_code}. Response: {response.text}")
                raise self.requests.RequestException("Recursion limit reached while fetching data from API.")
            wait_time = int(response.headers.get("Retry-After", 1))
            self.log.warning(f"Rate limit exceeded! Waiting for {wait_time} seconds.")
            self.time.sleep(wait_time)
            return self.make_request(subpath, date=date, itemkey=itemkey, template=template, _depth=_depth + 1) # Retry the request
        



        try:
            data = response.json()
        except self.json.JSONDecodeError as e:
            self.log.error(f"Failed to decode JSON response from {subrequest}. Response: {response.text}")
            raise e #Peak

        data = self.strip_all(subpath if template is None else template,data) # Strip the data to only include the fields we care about
        
        return data


    def fetch_index(self,) -> list[dt]:
        """This function fetches and processes the index of the Fortnite API (all available days to load)"""
        out = []
        self.log.info(f"Fetching index from API for {self.dataset}")
        try:
            req = self.make_request(self.Endpoint.game_history_index)["data"] # Should be list of dt strings in "YYYY-MM-DD"
            for x in req:
                try:
                    out.append(self.dt.strptime(x, "%Y-%m-%d"))
                except ValueError as e:
                    self.log.error(f"Invalid date format in index: {x}. Error: {self.tb.format_exc()}")
                    self.log.info(f"original request: {req}")
                    raise e
                    
        except Exception as e:
            self.log.error(f"Failed to fetch index from API. Error: {self.tb.format_exc()}")
        if len(out) == 0:
            self.log.warning(f"No valid dates found in index for {self.dataset}. Returning empty list.")
        else:
            self.log.info(f"Historic data available from {min(out)} to {max(out)}")
        return out # 0->len(out)-1: newest->oldest

    def stripper(self, data, template:dict) -> Any:
        """One of the rare instances where recursive shit like this makes it easier to read."""
        if isinstance(data, str):
            # End reached, return it
            return data
        if isinstance(data, list):
            # More than one element do the same for each element in the list
            return [self.stripper(element, template) for element in data]
        if isinstance(data, dict):
            # Filter
            return {key: self.stripper(value, template[key]) for key, value in data.items() if key in template.keys()}
        return data



    def strip_all(self, template:Endpoint|dict , data:dict) -> dict:
        """This function will strip all fields from the data that are not in the template.
        -> used for reducing unnessacary information."""
        if isinstance(template, self.Endpoint):
            if self.EndpointTemplates[template] == {}:
                return data # Return all
            else:
                return self.stripper(data, self.EndpointTemplates[template])
        else:
            return self.stripper(data, template)

    def get_picture(self, itemkey:str) -> PilImage.Image|None:
        """This function fetches the item history for the given item key and returns the latest image as a PIL Image"""
        template = {
            "data": {
                "item": {
                    "images": {
                        "card": "",
                        "render": ""
                    },
                    "contents": {
                        "image": ""
                    }
                }
            }
        }
        try:
            req = self.make_request(self.Endpoint.item_history, itemkey=itemkey, template=template)
        except self.requests.RequestException as e:
            self.log.warning(f"No images found for item {itemkey}. Returning None.")
            return None
        req = req["data"]["item"]
        image_urls = [req["images"]["card"], req["images"]["render"]] + [req["contents"][x]["image"] for x in range(len(req["contents"]))]
        if len(image_urls) == 0 or not any(image_urls):
            self.log.warning(f"No images found for item {itemkey}. Returning None.")
            return None

        with self.shelve.open(self.data_dir / "image_cache.shelf") as shelf:
            for url in image_urls:
                if url is not None:
                    try:
                        if url not in shelf:
                            response = self.requests.get(url, timeout=10)
                            response.raise_for_status()
                            bio = self.BytesIO(response.content)

                            shelf[url] = bio
                        else:
                            self.log.debug(f"Using cached image for {itemkey}.")
                            bio = shelf[url]
                        return self.PilImage.open(bio)
                    except Exception as e:
                        self.log.error(f"Failed to fetch image from {url}. Error: {self.tb.format_exc()}")
        return None

        

    def dict_to_df(self, data:dict) -> tuple[df, df]:
        """Last conversion of the raw dictionary data to a pandas dataframe."""
        Prices_dict = {}
        info_dict = {}

        unnamed_item = 0
        priclen = 0
        for date in data.keys():
            for section_idx, section in enumerate(data[date]["data"]["shop"]["sections"]):
                for item_idx, item in enumerate(section["items"]):
                    item_key = item.get("itemKey")
                    if item_key is None:
                        name = (item.get("name") or "").strip()
                        item_type = (item.get("type") or "").strip()

                        if name and item_type:
                            item_key = "fallback:" + self.json.dumps([name, item_type], ensure_ascii=False)
                        else:
                            item_key = f"anonymous:{date:%Y-%m-%d}:{section_idx}:{item_idx}"
                        unnamed_item += 1
                    Prices_dict[priclen] = [date,item_key,section["title"], item["price"]["amount"]]
                    priclen += 1
                    info_dict[item_key] = [item["name"], item["type"], item["rarity"]["name"] if item["rarity"] is not None else None]

        Prices = self.df.from_dict(Prices_dict, orient="index", columns=["Date", "ItemKey", "Section", "Price"])
        Info = self.df.from_dict(info_dict, orient="index", columns=["Name", "Type", "Rarity"])
        Prices = Prices.set_index(["Date", "ItemKey"])
        Info.index.name = "ItemKey"
        self.log.warning(f"{unnamed_item}/{priclen} ({unnamed_item/priclen*100:.2f}%) Items found without ItemKey!") if unnamed_item > 0 else None
        return Prices, Info

    def fetch_data(self,
                   timespan:tuple[dt, dt]|None = None,
                   force_update:bool = False,
                   progress_callback:Callback=NoCallback(),
                   load_last_days:int = 30,
                   ignore_failed:bool = False,
                   add_failed:bool = False) -> tuple[df, df]:
        """This function will fetch the Fortnite dataset from the API and save it to a file under the given path
        The full path of the file will be returned.
        timespan: tuple[dt, dt] | None: A tuple containing the start and end dates for the data to be fetched.
        force_update: bool: If True, will load the data from the API even if the file is already present.
        data_dir: str: The directory to save the data to. (defaults to "data")
        load_last_days: int: The number of days to load data for (defaults to 30, just used for testing; starts from today + load_last_days, e.g.: 0 = today; 1 = today+yesterday; ...)

        returns: tuple[pd.DataFrame, pd.DataFrame]: A tuple containing the Prices and Info dataframes.

        The DataFrames are of the following format:
        Prices: [Date, ItemKey], Section, Price
        Info: [ItemKey], Name, Type, Rarity
        -> The Info dataframe contains information about the items, e.g.: please 
        

        This entire function is less than ideal, but it should work.
        
        """

        def sanatize(date):
            # This (and the function below) are a result of idiotic architectural decisions made by myself.
            # I should have just kept the dates as strings instead of insisting on using dt.
            # Then again, date offsets would be a pain.
            # Then again again, I could have just converted the strings to dt objects and then back.
            return date.replace(hour=0, minute=0, second=0, microsecond=0)
        def sanatize_all(iteratable):
            for x in iteratable:
                yield sanatize(x) # Nice, yield

        if timespan is None:
            timespan = (sanatize(self.dt.today() - self.td(days=load_last_days)), sanatize(self.dt.today())) # This is the behavior for now (last 30 days)

        self.log.info(f"Fetching data for {self.dataset} from {timespan[0]} to {timespan[1]} (days: {(timespan[1]-timespan[0]).days+1})")

        assert isinstance(timespan, tuple), f"Timespan must be a tuple, got {type(timespan)}"
        assert len(timespan) == 2, f"Timespan must be a tuple of length 2, got {len(timespan)}"
        assert all(isinstance(x, self.dt) for x in timespan), f"Timespan must be a tuple of datetime objects, got {tuple(type(x) for x in timespan)}"
        assert timespan[0] <= timespan[1], f"Timespan must be in ascending order, got {timespan[0]} > {timespan[1]}"

        if self.data_dir.exists():
            if self.data_dir.is_file():
                raise NotADirectoryError(f"Data directory should point to a directory, not to a file! {self.data_dir}")
        else:
            try:
                self.data_dir.mkdir(parents=True, exist_ok=True) # This feels somewhat dangerous...
            except Exception as e:
                self.log.error(f"Failed to create data directory {self.data_dir}. Error: {self.tb.format_exc()}")
                raise e
            
        # directory should be something like data_dir/fortnite now
        # cache will store the raw json responses from the API.
        # Since this is an historic API, the data shouldn't change, so this will be useful

        # Directory exists
        # Scheme should be: data_dir/dataset/YYYY-MM-DD.json
        start_date, end_date = sanatize_all(timespan)

        dates_to_fetch = set(start_date + self.td(days=x) for x in range((end_date - start_date).days + 1)) # List of all days in the timespan


        existing = {}
        self.log.info("Reading cached data...")
        with self.shelve.open(str(self.data_dir / "cache.shelf")) as shelf:
            for x in dates_to_fetch:
                if (res := shelf.get(x.strftime("%Y-%m-%d"), None)) is not None:
                    existing[x] = res
            # Read all available dates from the cache
        self.log.info(f"Finished reading cached data. ({len(existing)}/{len(dates_to_fetch)})")

        if force_update:
            self.log.info("Force update enabled, ignoring cached data.")
            existing = {}

        

        dates_to_fetch = set(sanatize_all(dates_to_fetch))

        existing_dates = set(existing.keys())

        if ignore_failed:
            with self.shelve.open(str(self.data_dir / "ignored_dates.shelf"), "c") as shelf:
                for x in dates_to_fetch:
                    if shelf.get(x.strftime("%Y-%m-%d"), None) is not None:
                        self.log.debug(f"Ignoring previously failed date {x}.")
                        existing_dates.add(x) # Add to existing dates so it won't be fetched again

        dates_to_fetch.difference_update(existing_dates)

        


        if len(dates_to_fetch) == 0:
            self.log.info("No new data to fetch. Returning existing data.")
            return self.dict_to_df(existing)

        """dates_available = set(self.fetch_index())
        assert len(dates_available) > 0, "No available dates found in the API. (perhaps retry; API might be down/sent invalid)"
        
        dates_available = set(sanatize_all(dates_available))
        existing_dates = set(sanatize_all(existing_dates))

        self.log.info(dates_to_fetch)

         # Remove dates that are already present in cache
        dates_to_fetch.intersection_update(dates_available) # Remove dates that are not available in the API
        # all dates in dates_to_fetch should now be valid querrieable dates that are not in cache."""

        self.log.info(f"Fetching data for {len(dates_to_fetch)} days from {start_date} to {end_date}.")

        
        failed_dates = []
        with self.shelve.open(str(self.data_dir / "cache.shelf"), "c") as shelf:
            data = {}
            self.log.info(f"Fetching data for {len(dates_to_fetch)} days from {start_date} to {end_date}.")
            succeeded = 0
            for i, date in enumerate(sorted(dates_to_fetch)):
                date_str = date.strftime("%Y-%m-%d")
                # This is where it begins...
                try:
                    requiem = self.make_request(self.Endpoint.game_history, date=date)
                    
                    # Save the data to cache

                    #validate

                    sections = requiem["data"]["shop"]["sections"]
                    assert isinstance(sections, list), f"{date_str}: expected a list of shop sections"

                    day_prices, _ = self.dict_to_df({date: requiem})
                    amounts = day_prices["Price"].dropna()

                    if not amounts.empty:
                        if not self.pd.api.types.is_numeric_dtype(amounts):
                            raise ValueError(f"{date_str}: prices must be numeric")

                        values = amounts.to_numpy(dtype=float, na_value=self.np.nan)
                        if not self.np.isfinite(values).all() or (values < 0).any():
                            raise ValueError(f"{date_str}: prices must be finite and non-negative")
                                    
                    shelf[date_str] = requiem # dt cannot be pickled apperantly...
                    data[date] = requiem
                    succeeded += 1
                except Exception as e:
                    self.log.error(f"Failed to fetch data for {date}. Error: {self.tb.format_exc()}")
                    failed_dates.append(date)
                    continue
                progress_callback(i, len(dates_to_fetch), False, data[date])
                
            progress_callback(succeeded, len(dates_to_fetch), True, "")

        self.log.info(f"Finished fetching data for {succeeded}/{len(dates_to_fetch)} days from {start_date} to {end_date}.")
        data = existing | data # Merge

        if failed_dates:
            self.log.info(f"Failed requests: {len(failed_dates)}/{len(dates_to_fetch)} ({len(failed_dates)/len(dates_to_fetch)*100:.2f}%)")

            if not ignore_failed:
                raise RuntimeError(failed_dates)
            elif add_failed:
                with self.shelve.open(str(self.data_dir / "ignored_dates.shelf"), "c") as shelf:

                    for date in failed_dates:
                        shelf[date.strftime("%Y-%m-%d")] = "x"


        
        # Now the cache should be filled with all available data for the requested timespan.
        return self.dict_to_df(data)
