import networkx as nx
import pickle
from pathlib import Path
import re
from matplotlib import pyplot as plt

# base = Path(r"C:\Users\fOest\PycharmProjects\diss-code\CSP\graphs")
base = Path(r"C:\Users\fOest\PycharmProjects\CommunicationGenerator\graphs")
file = "1-MVLV-urban-all-2-no_sw_fixed2.pkl_reducted=0.5_r_n=0.3_w_geo=1_w_hops=0_w_degrees=0_comp_factor=50_br_edge=3000_core=1000.pkl"
# file = "1-MVLV-rural-all-0-no_sw_fixed.pkl_reducted=0.5_r_n=0.3_w_geo=1_w_hops=0_w_degrees=0_comp_factor=50_br_edge=3000_core=10000.pkl"
# file2 = "1-MVLV-rural-all-0-no_sw_fixed.pkl_reducted=0.5_r_n=1_w_geo=1_w_hops=1_w_degrees=1_comp_factor=50_br_edge=3000_core=10000.pkl"
with open(base / file, 'rb') as outfile:
    G = pickle.load(outfile)

server_nodes = [
    node.name for node in G.servers
]

# Teilgraph ohne Server erstellen
G_plot = G.subgraph(
    set(G.nodes) - set(server_nodes)
).copy()
G_plot.ot_devices = G.ot_devices
G_plot.n_areas = G.n_areas
G_plot.routers = G.routers
G_plot.servers = G.servers


graph = G

stats = {'n_lv_loads': len([ot for ot in graph.ot_devices if "LV_Load" in ot]),
         'n_mv_loads': len([ot for ot in graph.ot_devices if "MV_Load" in ot]),
         'n_mv_PV': len([ot for ot in graph.ot_devices if "MV_PV" in ot]),
         'n_lv_PV': len([ot for ot in graph.ot_devices if "LV_PV" in ot]),
         'n_lv_bat': len([ot for ot in graph.ot_devices if "LV_bat" in ot]),
         'n_mv_BM': len([ot for ot in graph.ot_devices if "MV_Bat" in ot]),
         'n_mv_BM': len([ot for ot in graph.ot_devices if "MV_Bat" in ot]),
         'n_mv_WP': len([ot for ot in graph.ot_devices if "MV_WP" in ot]),
         'n_mv_Hydro': len([ot for ot in graph.ot_devices if "MV_Hydro" in ot]),
         'n_HVMV_Trafo': len([ot for ot in graph.ot_devices if "HVMV_Trafo" in ot]),
         'n_MVLV_Trafo': len([ot for ot in graph.ot_devices if "MVLV_Trafo" in ot]),
         'n_swtich': len([ot for ot in graph.ot_devices if "switch" in ot]),
         'router': len([ot for ot in graph.routers]),
         }
servers = [s.name for s in graph.servers]
print("Serverliste: ", servers[:10])
print("Serverknoten im Graphen:",
      [n for n in graph.nodes if str(n).startswith("S")][:10])
list_of_items_to_show = servers + graph.routers
G_plot = graph.subgraph(list_of_items_to_show).copy()
#rint(stats)
G_plot.plot(legend=True)
# nx.draw(graph, pos=pos)
# plt.show()