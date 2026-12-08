#ifndef UNIONFIND
#define UNIONFIND

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

/*
 * Union-Find (disjoint-set) with union by rank and path compression.
 *
 * Elements are identified by their node id. Ids need not be contiguous: the
 * structure stores one slot per id in [0, max id] so that 'find' and 'merge'
 * are plain array accesses (no hashing). Ids that were not given to the
 * constructor are simply never used.
 *
 * The list of member ids is only needed for printing ('draw' and operator<<).
 * It never changes, so it is shared between copies.
 */
struct UnionFind
{
  explicit UnionFind(const std::vector<unsigned int>& uf_nodes)
      : members{std::make_shared<const std::vector<unsigned int>>(uf_nodes)}
  {
    unsigned int max_id{0};
    for (auto node_id : uf_nodes) max_id = std::max(max_id, node_id);
    parent.resize(uf_nodes.empty() ? 0 : max_id + 1);
    rank.resize(parent.size());
    reset();
  }

  UnionFind(const UnionFind&) = default;
  UnionFind& operator=(const UnionFind&) = default;
  UnionFind(UnionFind&&) noexcept = default;
  UnionFind& operator=(UnionFind&&) noexcept = default;

  // Put every element back in its own singleton set
  void reset()
  {
    for (unsigned int i{0}; i < parent.size(); ++i) parent[i] = i;
    std::fill(rank.begin(), rank.end(), 0);
  }

  friend std::ostream& operator<<(std::ostream& os, const UnionFind& uf)
  {
    for (auto node_id : *uf.members)
      os << node_id << "->" << uf.parent[node_id] << ",";
    return os;
  }

  /*
   * Get the root of the tree (i.e. the representative) to which belongs the
   * node. A standalone node is the root of its own tree. Path compression is
   * done at the same time (iteratively, so there is no recursion).
   */
  unsigned int find(unsigned int node_id)
  {
    unsigned int root{node_id};
    while (parent[root] != root) root = parent[root];

    // Path compression: make every node on the path point to the root
    while (parent[node_id] != root)
    {
      unsigned int next{parent[node_id]};
      parent[node_id] = root;
      node_id = next;
    }
    return root;
  }

  /*
   * Merge subset (i.e. Union by rank operation):
   * Unites the set that includes node1 and the set that includes node2.
   */
  void merge(unsigned int node1_id, unsigned int node2_id)
  {
    unsigned int root1{find(node1_id)};
    unsigned int root2{find(node2_id)};

    // Nodes are in the same set, no need to unite
    if (root1 == root2) return;

    /* Attach smaller rank tree under root of high rank tree */
    if (rank[root1] < rank[root2])
    {
      parent[root1] = root2;
    }
    else if (rank[root1] > rank[root2])
    {
      parent[root2] = root1;
    }
    else
    {
      // Ranks are equal, attach root2 to root1 and increase root1's rank
      parent[root2] = root1;
      rank[root1] += 1;
    }
  }

  /*
   * Draw the tree structure in a hierarchical format
   */
  void draw(std::ostream& os = std::cout) const
  {
    if (members->empty())
    {
      os << "Empty Union-Find structure\n";
      return;
    }

    // Build adjacency list for the tree using node IDs
    std::map<unsigned int, std::set<unsigned int>> children;
    std::set<unsigned int> roots;

    for (auto node_id : *members)
    {
      unsigned int parent_id = parent[node_id];
      if (node_id == parent_id)
        roots.insert(node_id);  // This is a root
      else
        children[parent_id].insert(node_id);
    }

    // Draw each connected component (tree)
    for (unsigned int root : roots)
    {
      drawTree(os, root, children, "", true);
      os << "\n";
    }

    // If there are no edges (all nodes are roots), show them as separate
    // components
    if (roots.size() == members->size())
    {
      os << "All nodes are separate:\n";
      for (unsigned int root : roots) os << root << " ";
      os << "\n";
    }
  }

private:
  // parent[id] is the parent of node 'id' (a root is its own parent)
  std::vector<unsigned int> parent;
  // Upper bound of the height of the tree rooted at a node
  std::vector<std::uint8_t> rank;
  // Ids of the elements (only used for printing)
  std::shared_ptr<const std::vector<unsigned int>> members;

  /*
   * Recursive helper function to draw a tree
   */
  void drawTree(std::ostream& os, unsigned int node_id,
                const std::map<unsigned int, std::set<unsigned int>>& children,
                const std::string& prefix, bool isLast) const
  {
    os << prefix << (isLast ? "└── " : "├── ");

    // Print node with rank information
    os << node_id << " (rank: " << static_cast<unsigned int>(rank[node_id])
       << ")";
    if (parent[node_id] == node_id) os << " [ROOT]";
    os << "\n";

    // Recursively draw children
    auto it = children.find(node_id);
    if (it != children.end())
    {
      const std::set<unsigned int>& nodeChildren = it->second;
      std::string newPrefix = prefix + (isLast ? "    " : "│   ");

      unsigned int count = 0;
      for (unsigned int child : nodeChildren)
      {
        bool childIsLast = (++count == nodeChildren.size());
        drawTree(os, child, children, newPrefix, childIsLast);
      }
    }
  }
};

#endif  // UNIONFIND
