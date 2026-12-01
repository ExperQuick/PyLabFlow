import os
import shutil

from .utils import Db
from .experiment import get_ppls, PipeLine


def corrupt_ppl(pplid: str):
    """
    Permanently deletes a pipeline's database records (including dependent
    `runnings` and `edges` rows) and removes its config and workflow artifacts
    from disk if the provided `pplid` exists and the user confirms the deletion.

    Args:
        pplid (str): The ID of the pipeline to be deleted.

    Raises:
        FileNotFoundError: If the database directory doesn't exist.
        sqlite3.Error: If there is an issue executing the SQL query.
    """
    P = PipeLine()
    data_path = os.path.abspath(P.settings["data_path"])
    db_path = os.path.join(data_path, "ppls.db")

    if pplid not in get_ppls():
        print(f"pplid {pplid} not found in the list of available pplids.")
        return

    print("Cross verify before deleting.")
    pplid1 = input("Enter the same pplid: ")
    if pplid != pplid1:
        print("pplid does not match. Deletion aborted.")
        return

    paths_to_delete = []
    cfg_path = os.path.join(data_path, "Configs", f"{pplid}.json")
    try:
        P.load(pplid=pplid)
        paths_to_delete = [P.get_path(p) for p in P.paths]
    except Exception:
        paths_to_delete = [cfg_path]

    # Use the Db class context manager for automatic connection management
    with Db(db_path=db_path) as db:
        try:
            db.execute("DELETE FROM runnings WHERE pplid = ?", (pplid,))
            db.execute("DELETE FROM edges WHERE prev = ? OR next = ?", (pplid, pplid))
            cur = db.execute("DELETE FROM ppls WHERE pplid = ?", (pplid,))
            if cur is None:
                print(f"Error deleting record for {pplid}.")
                return
        except Exception as e:
            print(f"Error deleting record: {e}")
            return

    for path in paths_to_delete:
        abs_path = os.path.abspath(path)
        try:
            in_data = os.path.commonpath([abs_path, data_path]) == data_path
        except ValueError:
            in_data = False
        if not in_data or not os.path.exists(abs_path):
            continue
        if os.path.isdir(abs_path):
            shutil.rmtree(abs_path)
        else:
            os.remove(abs_path)

    print(f"Record with pplid {pplid} has been corrupted.")
