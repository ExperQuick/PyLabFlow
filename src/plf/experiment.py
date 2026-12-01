"""
This module  have all  function  for initiating pipeline and training
"""

from typing import Optional, Dict, List, Union, Any
import json
import os
import shutil
from collections import defaultdict
import pandas as pd

from .context import get_shared_data
from .utils import Db, filter_configs, get_matching, is_comp
from ._pipeline import PipeLine, TransferContext


__all__ = [
    "PipeLine",
    "TransferContext",
    "get_ppls",
    "get_ppl_details",
    "get_ppl_status",
    "multi_run",
    "get_runnings",
    "archive_ppl",
    "delete_ppl",
    "transfer_ppl",
    "group_by_common_columns",
    "filter_ppls",
    "get_matching_ppls",
]


def get_ppls() -> List[str]:
    """
    Retrieves a list of all pipeline IDs from the database.

    Returns
    -------
    list of str
        A list containing all pipeline IDs.
    """
    db = Db(db_path=f"{get_shared_data()['data_path']}/ppls.db")
    rows = db.query("SELECT pplid from ppls")
    db.close()
    rows = [i[0] for i in rows]
    return rows



def get_ppl_details(ppls: Optional[list] = None) -> pd.DataFrame:
    ppls = get_ppls() if ppls is None else ppls
    records = {}

    for pplid in ppls:
        P = PipeLine(pplid=pplid)
        wf = P.cnfg['workflow'].get('loc', f"workflow_{pplid}")  # fallback if 'loc' missing

        P.workflow = P.load_component(**P.cnfg['workflow'])
        data = {}
        for comp_name in P.workflow.template:
            comp_cfg = P.cnfg['args'][comp_name]
            data[comp_name] = comp_cfg['loc'] if is_comp(comp_cfg) else comp_cfg

        # Save data under this workflow and pipeline ID
        if wf not in records:
            records[wf] = {}
        records[wf][pplid] = data

    # Convert each workflow's dict of pipeline data to a DataFrame
    for wf_key in records:
        records[wf_key] = pd.DataFrame.from_dict(records[wf_key], orient='index')

    # If only one workflow, return its DataFrame directly
    if len(records) == 1:
        return next(iter(records.values()))

    # Otherwise, return dict of DataFrames keyed by workflow
    return records

def get_ppl_status(ppls: Optional[list] = None) -> pd.DataFrame:
    data = { }
    ppls = get_ppls() if ppls is None else ppls
    for i in ppls:
        P = PipeLine(pplid=i)
        data[i] = P.status()
    df = pd.DataFrame.from_dict(data, orient='index')
    return df

def multi_run(ppls: Union[List[str], Dict[str, Any]]) -> None:
    """
    Prepare and run multiple pipelines sequentially.

    Parameters
    ----------
    ppls : list[str] or dict[str, Any]
        Pipeline IDs (or dictionary keyed by pipeline ID) to run.

    Raises
    ------
    ValueError
        If any pipeline ID in `ppls` is not found in the existing pipelines.
    """
    if isinstance(ppls, str):
        ppls = [ppls]
    exs = get_ppls()
    missing = [p for p in ppls if p not in exs]
    if missing:
        raise ValueError(
            f"Unknown pipeline ID(s): {', '.join(missing)}. "
            f"pplids should be from {', '.join(exs)}"
        )
    for exp in ppls:
        P = PipeLine(pplid=exp)
        P.prepare()
        P.run()


def get_runnings():
    with Db(db_path=f"{get_shared_data()['data_path']}/ppls.db") as db:
        cursor = db.execute("SELECT * FROM runnings")
        rows = cursor.fetchall()
        col_names = [desc[0] for desc in cursor.description]

    return pd.DataFrame(rows, columns=col_names)



def archive_ppl(ppls: List[str], reverse: bool = False) -> None:

    """
    Archive or unarchive pipelines by moving their related files
    between active and archived folders.

    Parameters
    ----------
    ppls : List[str]
        Pipeline IDs to archive or unarchive.
    reverse : bool, optional
        If True, unarchive instead of archive. Default is False.
    """

    if isinstance(ppls, str):
        ppls = [ppls]

    data_path = os.path.abspath(get_shared_data()["data_path"])  # Normalize path

    def make_dst_path(src_path: str) -> str:
        """Insert or remove 'Archived' after data_path based on reverse flag."""
        rel = os.path.relpath(src_path, data_path)
        parts = rel.split(os.sep)
        if reverse:
            if parts[0] == "Archived":
                return os.path.join(data_path, *parts[1:])
            else:
                raise ValueError(f"Path is not archived: {src_path}")
        else:
            return os.path.join(data_path, "Archived", *parts)

    for pplid in ppls:
        file_moves = []
        db = None
        try:
            # Choose correct DB
            db_path = os.path.join(data_path, "Archived" if reverse else "", "ppls.db")
            db = Db(db_path=db_path)

            if not reverse:
                df = get_runnings()
                if pplid in df["pplid"].values:
                    print(f"pplid: {pplid} is running ")
                    print(df[df["pplid"] == pplid].values)
                    continue

            # Prepare pipeline
            P = PipeLine()
            if reverse:
                cfg_path = os.path.join(data_path, "Archived", "Configs", f"{pplid}.json")
                if not os.path.exists(cfg_path):
                    print(f"Missing archived config for {pplid}: {cfg_path}")
                    continue
                with open(cfg_path, encoding="utf-8") as fl:
                    P.cnfg = json.load(fl)
                    P.pplid = P.cnfg["pplid"]
                    P.settings = P.settings.copy()
                    P.settings["data_path"] = os.path.join(P.settings["data_path"], "Archived")
            else:
                P.load(pplid=pplid)

            file_paths = [P.get_path(p) for p in P.paths]

            for src in file_paths:
                src = os.path.abspath(src)

                try:
                    in_data_path = os.path.commonpath([src, data_path]) == data_path
                except ValueError:
                    in_data_path = False
                if not in_data_path:
                    print(f"Skipping unrelated file: {src}")
                    continue

                try:
                    dst = make_dst_path(src)
                except ValueError as ve:
                    print(ve)
                    continue

                if os.path.exists(src):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)
                    file_moves.append((dst, src))  # for rollback
                else:
                    print(f"Missing file: {src}")

            # DB transfer
            rows = db.query("SELECT pplid, args_hash FROM ppls WHERE pplid = ?", (pplid,))
            if not rows:
                print(f"{pplid} not found in DB.")
            else:
                dest_db_path = os.path.join(data_path, "" if reverse else "Archived", "ppls.db")
                dest_db = Db(db_path=dest_db_path)
                dest_db.execute("INSERT INTO ppls (pplid, args_hash) VALUES (?, ?)", rows[0])
                dest_db.close()
                db.execute("DELETE FROM ppls WHERE pplid = ?", (pplid,))

            print(f"{pplid} {'unarchived' if reverse else 'archived'} successfully")

        except Exception as e:
            print(f"Error while processing {pplid}: {e}")
            for dst, src in reversed(file_moves):
                try:
                    os.makedirs(os.path.dirname(src), exist_ok=True)
                    shutil.move(dst, src)
                    print(f"Rolled back {dst} → {src}")
                except Exception as rollback_err:
                    print(f"Rollback failed for {dst}: {rollback_err}")

        finally:
            if db is not None:
                db.close()

def filter_ppls(
        query: str, ppls: Optional[List[str]] = None, params: bool = False
    ) -> list:
    """
    Filters pipelines based on a query string applied to their configurations.

    Parameters
    ----------
    query : str
        A query string used to filter pipeline configurations.
    ppls : list or None, optional
        List of pipeline IDs to filter. If None, all pipelines are considered.
    params : bool, optional
        Whether to return parameters of matching pipelines along with their IDs.

    Returns
    -------
    list
        Filtered list of pipeline IDs or tuples of (pplid, params) if `params` is True.
    """
    ppls = get_ppls() if ppls is None else ppls

    def loader(pplid):
        P = PipeLine()
        P.load(pplid=pplid)
        return P.cnfg["args"]

    return filter_configs(query, ppls, loader, params)

def get_matching_ppls(
        base_pplid: str, query: Optional[str] = None, include=False
    ) -> List:
    """
    Retrieve pipelines matching a base pipeline ID and optional query.

    Parameters
    ----------
    base_pplid : str
        The base pipeline ID to compare against.
    query : str or None, optional
        Optional query string to filter matching pipelines.

    Returns
    -------
    list
        A list of pipeline IDs matching the criteria.
    """

    def loader(pplid):
        P = PipeLine()
        P.load(pplid=pplid)
        return P.cnfg

    return get_matching(
        base_id=base_pplid,
        get_ids_fn=get_ppls,
        loader_fn=loader,
        query=query,
        include=include,
    )


def delete_ppl(ppls: List[str]) -> None:
    """
    Permanently delete archived pipelines, including config files,
    workflow artifacts, and database records.

    Parameters
    ----------
    ppls : list[str]
        List of pipeline IDs to delete from archive.
    """
    settings = get_shared_data()
    if isinstance(ppls, str):
        ppls = [ppls]

    data_path = os.path.abspath(settings["data_path"])
    archive_path = os.path.join(data_path, "Archived")
    db_path = os.path.join(archive_path, "ppls.db")

    if not os.path.exists(db_path):
        print("Archived DB not found.")
        return

    db = Db(db_path=db_path)
    try:
        existing = [i[0] for i in db.query("SELECT pplid FROM ppls")]

        for pplid in ppls:
            if pplid not in existing:
                print(f"Pipeline '{pplid}' not found in archive. Skipping.")
                continue

            try:
                cfg_path = os.path.join(archive_path, "Configs", f"{pplid}.json")
                paths_to_delete = []
                if os.path.exists(cfg_path):
                    P = PipeLine()
                    P.settings = P.settings.copy()
                    P.settings["data_path"] = archive_path
                    with open(cfg_path, encoding="utf-8") as fl:
                        P.cnfg = json.load(fl)
                    P.pplid = P.cnfg.get("pplid", pplid)
                    try:
                        paths_to_delete = [P.get_path(p) for p in P.paths]
                    except Exception as wf_err:
                        print(f"Warning: could not resolve workflow paths for '{pplid}': {wf_err}")
                        paths_to_delete = [cfg_path]
                else:
                    print(f"Config file not found: {cfg_path}")

                for path in paths_to_delete:
                    abs_path = os.path.abspath(path)
                    try:
                        in_archive = os.path.commonpath([abs_path, archive_path]) == archive_path
                    except ValueError:
                        in_archive = False
                    if not in_archive:
                        print(f"Skipping unrelated file: {abs_path}")
                        continue
                    if os.path.exists(abs_path):
                        if os.path.isdir(abs_path):
                            shutil.rmtree(abs_path)
                        else:
                            os.remove(abs_path)
                        print(f"Deleted: {abs_path}")

                # Delete DB entry
                db.execute("DELETE FROM ppls WHERE pplid = ?", (pplid,))
                print(f"Deleted DB record for: {pplid}")

            except Exception as e:
                print(f"Error while deleting '{pplid}': {e}")
    finally:
        db.close()


def _ensure_ppls_db(db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with Db(db_path=db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS ppls (
                pplid TEXT PRIMARY KEY,
                args_hash TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'init'
                    CHECK(status IN ('init', 'running', 'frozen', 'cleaned')),
                created_time TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def transfer_ppl(
    ppls: List[str], transfer_type: str = "export", mode: str = "copy", env=True
) -> None:
    """
    Transfers pipeline data between main storage and local Transfer folder.

    Parameters
    ----------
    ppls : list[str]
        List of pipeline IDs to transfer.
    transfer_type : str, optional
        Type of transfer, either 'export' (default) or 'import'.
    mode : str, optional
        Transfer mode, either 'copy' (default) or 'move'.
    env : bool, optional
        Retained for signature compatibility.
    """
    settings = get_shared_data()

    if isinstance(ppls, str):
        ppls = [ppls]

    if mode not in ("copy", "move"):
        raise ValueError(f"Invalid mode: {mode}. Expected 'copy' or 'move'.")

    base_path = os.path.abspath(settings["data_path"])
    transfer_path = os.path.join(base_path, "Transfer")

    if transfer_type == "export":
        source = base_path
        destin = transfer_path
        _ensure_ppls_db(os.path.join(destin, "ppls.db"))
    elif transfer_type == "import":
        source = transfer_path
        destin = base_path
        if not os.path.exists(os.path.join(source, "ppls.db")):
            raise FileNotFoundError(f"Transfer DB not found: {os.path.join(source, 'ppls.db')}")
    else:
        raise ValueError(
            f"Invalid transfer_type: {transfer_type}. Expected 'export' or 'import'."
        )

    src_db = Db(db_path=os.path.join(source, "ppls.db"))
    dest_db = Db(db_path=os.path.join(destin, "ppls.db"))
    try:
        src_rows = {
            row[0]: row
            for row in src_db.query("SELECT pplid, args_hash, status FROM ppls")
        }
        invalid = [p for p in ppls if p not in src_rows]
        if invalid:
            raise ValueError(f"One or more of ppls: {invalid} is/are invalid")

        if transfer_type == "export" and mode == "move":
            running_df = get_runnings()
            running = [p for p in ppls if p in running_df["pplid"].values]
            if running:
                raise RuntimeError(f"Cannot move running pipeline(s): {', '.join(running)}")

        for pplid in ppls:
            cfg_path = os.path.join(source, "Configs", f"{pplid}.json")
            if not os.path.exists(cfg_path):
                raise FileNotFoundError(f"Config not found for {pplid}: {cfg_path}")

            P = PipeLine()
            P.settings = P.settings.copy()
            P.settings["data_path"] = source
            with open(cfg_path, encoding="utf-8") as fl:
                P.cnfg = json.load(fl)
            P.pplid = P.cnfg.get("pplid", pplid)

            file_paths = [P.get_path(p) for p in P.paths]
            for src in file_paths:
                abs_src = os.path.abspath(src)
                try:
                    in_source = os.path.commonpath([abs_src, source]) == source
                except ValueError:
                    in_source = False
                if not in_source or not os.path.exists(abs_src):
                    continue

                rel = os.path.relpath(abs_src, source)
                abs_dst = os.path.join(destin, rel)
                os.makedirs(os.path.dirname(abs_dst), exist_ok=True)

                if mode == "copy":
                    if os.path.isdir(abs_src):
                        shutil.copytree(abs_src, abs_dst, dirs_exist_ok=True)
                    else:
                        shutil.copy2(abs_src, abs_dst)
                else:
                    shutil.move(abs_src, abs_dst)

            pid, args_hash, status = src_rows[pplid]
            dest_db.execute(
                "INSERT OR REPLACE INTO ppls (pplid, args_hash, status) VALUES (?, ?, ?)",
                (pid, args_hash, status),
            )
            if mode == "move":
                src_db.execute("DELETE FROM ppls WHERE pplid = ?", (pplid,))

        print(f"{ppls} are transferred successfully")
    finally:
        src_db.close()
        dest_db.close()


def group_by_common_columns(
    records: Dict[str, pd.DataFrame],
    ) -> Dict[frozenset, List[str]]:
    """
        Group pipeline records by their common set of DataFrame columns.

        Parameters
        ----------
            records (dict): A dictionary where keys are pipeline IDs and values are pandas DataFrames
                            (e.g., training histories with various metrics).

        Returns
        -------
            dict: A dictionary mapping each unique set of column names (as a `frozenset`) to a list of
                pipeline IDs sharing that column structure.

        Example
        -------
            >>> records = {
            ...     "exp1": pd.DataFrame(columns=["epoch", "train_loss", "val_loss"]),
            ...     "exp2": pd.DataFrame(columns=["epoch", "train_loss", "val_loss"]),
            ...     "exp3": pd.DataFrame(columns=["epoch", "accuracy", "val_accuracy"])
            ... }
            >>> group_by_common_columns(records)
            {
                frozenset({'epoch', 'train_loss', 'val_loss'}): ['exp1', 'exp2'],
                frozenset({'epoch', 'accuracy', 'val_accuracy'}): ['exp3']
            }
    """
    cols = {k: frozenset(v.columns) for k, v in records.items()}
    group_map = defaultdict(list)
    for k, colset in cols.items():
        group_map[colset].append(k)
    return group_map
