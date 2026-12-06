"""Common box taxonomy, joined by semantic class rather than source IDs."""

CLASSES = ("longitudinal_crack", "transverse_crack", "alligator_crack", "pothole")
RDD = {code: index for index, code in enumerate(("D00", "D10", "D20", "D40"))}
# RDD2018 groups several damage types under D40 and uses its native taxonomy.
MAPPINGS = {
    "rdd2022": RDD,
    "rdd2020": RDD,
    "uav-pdd2023": {
        "LC": 0, "LONGITUDINAL CRACK": 0,
        "TC": 1, "TRANSVERSE CRACK": 1,
        "AC": 2, "ALLIGATOR CRACK": 2,
        "PH": 3, "POTHOLE": 3,
    },
}


COUNTRY_DOMAINS = ("czech", "india", "japan", "norway", "united-states", "china")


def valid_source(name):
    return name in MAPPINGS or any(name == f"{dataset}-{country}"
                                   for dataset in ("rdd2022", "rdd2020") for country in COUNTRY_DOMAINS)


def mapping_for(name):
    if not valid_source(name):
        raise ValueError(f"Unknown detection source: {name}")
    return MAPPINGS.get(name, RDD)


def source_membership(source, view):
    view = view.removesuffix("-balanced")
    return (source == view or view == "pooled" or
            (view in {"rdd2022", "rdd2020"} and source.startswith(view + "-")))
