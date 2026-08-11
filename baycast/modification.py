#!/usr/bin/env python
"""
Script houses the base SimMod class for formating baycast instances 
"""
import numpy as np


class SimModify():

    def __init__(self):
        pass
    

    # MARK: Inflow/Outflow Modification Methods
    
    def _print_flow(self, name: str, type: str):
        """
        Print out a flow from inflow settings or outflow settings by name. Only 1 flow at a time

        **Inputs**
            name (str) : Name of the flow as defined in inflow_settings or outflow_settings
            type (str) : "inflow" or "outflow" to specify which settings list to search
        **Outputs**
            dict of the flow attributes if found, otherwise raises KeyError
        """
        if type == "inflow":
            flow = next(
                (item for item in self.inflow_settings if item.get("name") == name),
                None
            )
        elif type == "outflow":
            flow = next(
                (item for item in self.outflow_settings if item.get("name") == name),
                None
            )
        else:
            raise ValueError("type must be 'inflow' or 'outflow'")

        if flow is None:
            raise KeyError(f"{type.capitalize()} '{name}' not found")
        
        return flow

    
    def set_inflow_attrs(self, inflow_name: str, adjusted_inflow: dict):
        """
        Update attributes for an existing inflow by name. Only 1 inflow at a time

        **Inputs**
            inflow_name (str) : Name of the inflow as defined in inflow_settings
            adjusted_inflow (dict) : Key/value pairs to update or add for this inflow
                e.g. {"salinity": 20, "ratio": 0.8}

        **Outputs**
            None, but updates the inflow_settings attribute of the Simulation instance 

        """

        if not isinstance(adjusted_inflow, dict):
                    raise TypeError("adjusted_inflow must be a dict")

        index = next(
            (i for i, item in enumerate(self.inflow_settings)
            if item.get("name") == inflow_name),
            None
        )

        if index is None:
            raise KeyError(f"Inflow '{inflow_name}' not found")


        # Update in place (merge semantics)
        self.inflow_settings[index].update(adjusted_inflow)
        return
    
    def set_outflow_attrs(self, outflow_name: str, adjusted_outflow: dict):
        """
        Update attributes for an existing outflow by name. Only 1 outflow at a time

        **Inputs**
            outflow_name (str) : Name of the outflow as defined in outflow_settings
            adjusted_outflow (dict) : Key/value pairs to update or add for this outflow
                e.g. {"type": "equation", "flow": lambda t: 100 if t.hour < 12 else 50}
        **Outputs**
            None, but updates the outflow_settings attribute of the Simulation instance
        """

        if not isinstance(adjusted_outflow, dict):
                    raise TypeError("adjusted_outflow must be a dict")

        index = next(
            (i for i, item in enumerate(self.outflow_settings)
            if item.get("name") == outflow_name),
            None
        )

        if index is None:
            raise KeyError(f"Outflow '{outflow_name}' not found")

        # Update in place (merge semantics)
        self.outflow_settings[index].update(adjusted_outflow)
        return

    
    def _add_flow_generic(self, new_flow: dict, type: str):
        """
        Hidden generic function to add a flow (inflow or outflow) to the respective settings list.
        """
         
        if not isinstance(new_flow, dict):
                    raise TypeError("new_flow must be a dict")

        if "name" not in new_flow:
            raise KeyError("new_flow must include a 'name' key")
        
        if "type" not in new_flow:
            raise KeyError("new_flow must include a 'type' key")
        
        if 'temp_ID' not in new_flow:
             new_flow['temp_ID'] = None
        if 'gage_ID' not in new_flow:
            new_flow['gage_ID'] = None
        if 'nwm_ID' not in new_flow:
            new_flow['nwm_ID'] = None
            new_flow["nwm_max"] = None

        if np.all([new_flow.get(key) is None for key in ['temp_ID', 'gage_ID', 'nwm_ID']]):
            if new_flow.get("type") == "equation":
                if "flow" not in new_flow:
                    raise KeyError("Inflow of type 'equation' must include a 'flow' key")
            else:
                 raise KeyError("Inflow of type 'gage' must include at least one of 'temp_ID', 'gage_ID', or 'nwm_ID'")

        if type == "inflow":
            exists = any(item.get("name") == new_flow["name"] for item in self.inflow_settings)
            if exists:
                raise ValueError(
                    f"Inflow '{new_flow['name']}' already exists. "
                    "Use set_inflow_attrs() to modify it."
                )
            self.inflow_settings.append(new_flow)

        elif type == "outflow":
            exists = any(item.get("name") == new_flow["name"] for item in self.outflow_settings)
            if exists:
                raise ValueError(
                    f"Outflow '{new_flow['name']}' already exists."
                )
            self.outflow_settings.append(new_flow)
        return
         

    def add_inflow(self, new_inflow: dict):
        """
        Add a new inflow to the inflwo_settings

        **Inputs**
            new_inflow (dict) : Key/value pairs defining the new inflow. 
                Must include a "name" key, lat, lon, gage_IDS, temp_IDs, nwm_IDs,
                and ratio. Can include salinity, but will default to 0 if not included.
                Can include a lambda function for time-varying inflows if gage_IDs are none

        **Outputs**
            None, but adds the new inflow to the inflow_settings attribute of the SimMod instance 
        ----------
        new_inflow : dict
            Key/value pairs defining the new inflow. Must include a "name" key.
        """
        self._add_flow_generic(new_inflow, "inflow")
        return

    def add_outflow(self, new_outflow: dict):
        """
        Add a new outflow to the outflow_settings

        **Inputs**
            new_outflow (dict) : Key/value pairs defining the new outflow. 
                Must include a "name" key, lat, lon, and type. Can include gage_IDS, temp_IDs, nwm_IDs,
                but if type is "gage" then at least one of those must be included. If type is "equation"
                then a "flow" key with a lambda function must be included.

        **Outputs**
            None, but adds the new outflow to the outflow_settings attribute of the SimMod instance 
        ----------
        new_outflow : dict
            Key/value pairs defining the new outflow. Must include a "name" key.
        """
        self._add_flow_generic(new_outflow, "outflow")
        return

