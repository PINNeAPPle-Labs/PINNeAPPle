"""Run after pip install 'pinneapple[llm]' ezdxf."""
import os
from pinneapple_llm.requirements_to_dxf import generate_dxf

if __name__ == "__main__":
    results = generate_dxf(
        api_key=os.environ["CAD_API_KEY"],
        base_url=os.environ["CAD_BASE_URL"],
        model=os.environ["CAD_MODEL"],
        provider=os.getenv("CAD_PROVIDER","anthropic"),
        requirements="Planar rectangular plate with four mounting holes, all dimensions in mm. Width and height are outer dimensions. Hole diameter 8 mm, centers 12 mm from each adjacent edge.",
        image=os.getenv("CAD_DRAWING"),
        ranges={"width":[100,200],"height":[60,100]},
        n_geometries=5,
        expected_bbox=lambda p:(p["width"],p["height"]),
        output_dir="cad_benchmark",
    )
    for row in results:
        print(row.get("dxf"),row.get("quality",{}).get("decision",row.get("decision")))
