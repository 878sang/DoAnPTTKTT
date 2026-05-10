#include <ga/ga.h>
#include <ga/std_stream.h>
#include <ga/GAStringGenome.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
#define DEFAULT_RUN_TARGET "C101-4"

struct Customer
{
  int id;
  double x, y;
  int demand;
  double ready, due, service;
};

struct Instance
{
  string name;
  int capacity = 0;
  vector<Customer> c;
};

struct Decoded
{
  vector<vector<int>> routes;
  int numRoutes = 0;
  double distance = 1e18;
  bool feasible = false;
};

struct Ctx
{
  Instance inst;
  vector<vector<double>> dist;
};

static Ctx *G = nullptr;

static double tr(int i, int j) { return G->dist[i][j]; }

Instance loadSolomon(const string &path)
{
  ifstream in(path);
  if (!in)
    throw runtime_error("Cannot open " + path);
  vector<string> lines;
  string s;
  while (getline(in, s))
    lines.push_back(s);
  if (lines.empty())
    throw runtime_error("Empty file " + path);

  Instance inst;
  inst.name = regex_replace(lines[0], regex("\\s+$"), "");
  for (size_t i = 0; i + 1 < lines.size(); ++i)
  {
    if (lines[i].find("NUMBER") != string::npos && lines[i].find("CAPACITY") != string::npos)
    {
      stringstream ss(lines[i + 1]);
      int nv = 0;
      ss >> nv >> inst.capacity;
      break;
    }
  }

  regex row(R"(^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$)");
  smatch m;
  for (auto &ln : lines)
  {
    if (regex_match(ln, m, row))
    {
      Customer c{};
      c.id = stoi(m[1]);
      c.x = stod(m[2]);
      c.y = stod(m[3]);
      c.demand = stoi(m[4]);
      c.ready = stod(m[5]);
      c.due = stod(m[6]);
      c.service = stod(m[7]);
      inst.c.push_back(c);
    }
  }
  sort(inst.c.begin(), inst.c.end(), [](const Customer &a, const Customer &b)
       { return a.id < b.id; });
  return inst;
}

bool routeFeasible(const vector<int> &route, double &distOut)
{
  double t = 0.0, d = 0.0;
  int load = 0, prev = 0;
  for (int id : route)
  {
    const auto &c = G->inst.c[id];
    load += c.demand;
    if (load > G->inst.capacity)
      return false;
    double arr = t + tr(prev, id);
    if (arr > c.due)
      return false;
    t = max(arr, c.ready) + c.service;
    d += tr(prev, id);
    prev = id;
  }
  t += tr(prev, 0);
  d += tr(prev, 0);
  if (t > G->inst.c[0].due)
    return false;
  distOut = d;
  return true;
}

bool betterRD(int r1, double d1, int r2, double d2)
{
  if (r1 != r2)
    return r1 < r2;
  return d1 < d2;
}

bool routeFeasibleWithTime(const vector<int> &route, double &distOut, double &endTime)
{
  double t = 0.0, d = 0.0;
  int load = 0, prev = 0;
  for (int id : route)
  {
    const Customer &c = G->inst.c[id];
    load += c.demand;
    if (load > G->inst.capacity)
      return false;
    double arr = t + tr(prev, id);
    if (arr > c.due)
      return false;
    t = max(arr, c.ready) + c.service;
    d += tr(prev, id);
    prev = id;
  }
  t += tr(prev, 0);
  d += tr(prev, 0);
  if (t > G->inst.c[0].due)
    return false;
  distOut = d;
  endTime = t;
  return true;
}

bool bestInsertionI1(const vector<int> &route, int cid, int &bestPos, double &bestC1)
{
  double baseD = 0.0, baseT = 0.0;
  if (!routeFeasibleWithTime(route, baseD, baseT))
    return false;
  bestPos = -1;
  bestC1 = 1e18;
  for (int p = 0; p <= (int)route.size(); ++p)
  {
    vector<int> nr = route;
    nr.insert(nr.begin() + p, cid);
    double nd = 0.0, nt = 0.0;
    if (!routeFeasibleWithTime(nr, nd, nt))
      continue;
    // I1-like: combine extra distance and schedule impact.
    double c1 = 1.0 * (nd - baseD) + 0.2 * max(0.0, nt - baseT);
    if (c1 < bestC1)
    {
      bestC1 = c1;
      bestPos = p;
    }
  }
  return bestPos >= 0;
}

Decoded decodeGenome(const GAStringGenome &g)
{
  Decoded out;
  int n = g.size();
  vector<int> order;
  order.reserve(n);
  vector<int> seen(G->inst.c.size(), 0);
  for (int i = 0; i < n; ++i)
  {
    unsigned char v = (unsigned char)g.gene(i);
    int cid = (int)v;
    if (cid <= 0 || cid >= (int)G->inst.c.size())
      continue;
    if (seen[cid])
      continue;
    seen[cid] = 1;
    order.push_back(cid);
  }

  vector<int> unrouted = order;
  double total = 0.0;
  while (!unrouted.empty())
  {
    int seed = unrouted.front();
    unrouted.erase(unrouted.begin());
    vector<int> route(1, seed);

    // Solomon I1-like incremental insertion.
    while (true)
    {
      int bestCid = -1;
      int bestPos = -1;
      double bestC2 = -1e18;
      for (int cid : unrouted)
      {
        int pos = -1;
        double c1 = 0.0;
        if (!bestInsertionI1(route, cid, pos, c1))
          continue;
        double c2 = 2.0 * tr(0, cid) - c1; // higher is better
        if (c2 > bestC2)
        {
          bestC2 = c2;
          bestCid = cid;
          bestPos = pos;
        }
      }
      if (bestCid < 0)
        break;
      route.insert(route.begin() + bestPos, bestCid);
      unrouted.erase(find(unrouted.begin(), unrouted.end(), bestCid));
    }

    double d = 0.0;
    if (!routeFeasible(route, d))
    {
      out.feasible = false;
      out.distance = 1e18;
      out.numRoutes = 1e9;
      return out;
    }
    out.routes.push_back(route);
    total += d;
  }

  out.numRoutes = (int)out.routes.size();
  out.distance = total;
  out.feasible = ((int)order.size() == (int)G->inst.c.size() - 1);
  if (!out.feasible)
  {
    out.numRoutes = 1e9;
    out.distance = 1e18;
  }
  return out;
}

static vector<int> extractOrder(const GAStringGenome &g)
{
  int n = g.size();
  vector<int> ord;
  ord.reserve(n);
  vector<int> seen(G->inst.c.size(), 0);
  for (int i = 0; i < n; ++i)
  {
    int cid = (unsigned char)g.gene(i);
    if (cid <= 0 || cid >= (int)G->inst.c.size() || seen[cid])
      continue;
    seen[cid] = 1;
    ord.push_back(cid);
  }
  for (int cid = 1; cid <= n; ++cid)
    if (!seen[cid])
      ord.push_back(cid);
  return ord;
}

static void setOrder(GAStringGenome &g, const vector<int> &ord)
{
  int n = g.size();
  for (int i = 0; i < n; ++i)
    g.gene(i, (char)ord[i]);
}

static vector<int> buildChildRouteBiased(const GAStringGenome &pa, const GAStringGenome &pb)
{
  int n = pa.size();
  vector<int> child;
  child.reserve(n);
  vector<int> used(n + 1, 0);

  Decoded da = decodeGenome(pa);
  if (!da.routes.empty())
  {
    int keepRoutes = max(1, (int)da.routes.size() / 3);
    vector<int> idx(da.routes.size());
    iota(idx.begin(), idx.end(), 0);
    for (int t = (int)idx.size() - 1; t > 0; --t)
      swap(idx[t], idx[GARandomInt(0, t)]);
    for (int k = 0; k < keepRoutes; ++k)
    {
      const auto &r = da.routes[idx[k]];
      for (int cid : r)
      {
        if (!used[cid])
        {
          used[cid] = 1;
          child.push_back(cid);
        }
      }
    }
  }

  vector<int> ob = extractOrder(pb);
  for (int cid : ob)
  {
    if (!used[cid])
    {
      used[cid] = 1;
      child.push_back(cid);
    }
  }
  return child;
}

int routeBasedCrossover(const GAGenome &p1, const GAGenome &p2, GAGenome *c1, GAGenome *c2)
{
  const auto &pa = (const GAStringGenome &)p1;
  const auto &pb = (const GAStringGenome &)p2;
  int n = pa.size();
  int nc = 0;

  if (c1)
  {
    auto &ch1 = (GAStringGenome &)*c1;
    vector<int> ord = buildChildRouteBiased(pa, pb);
    if ((int)ord.size() == n)
    {
      setOrder(ch1, ord);
      nc++;
    }
  }
  if (c2)
  {
    auto &ch2 = (GAStringGenome &)*c2;
    vector<int> ord = buildChildRouteBiased(pb, pa);
    if ((int)ord.size() == n)
    {
      setOrder(ch2, ord);
      nc++;
    }
  }
  return nc;
}

int guidedMutator(GAGenome &gg, float pmut)
{
  auto &g = (GAStringGenome &)gg;
  int n = g.size();
  if (n <= 2 || GARandomFloat() > pmut)
    return 0;

  vector<int> ord = extractOrder(g);
  int i = GARandomInt(0, n - 1);
  int cid = ord[i];

  int bestj = i;
  double bestScore = 1e18;
  for (int j = 0; j < n; ++j)
  {
    if (j == i)
      continue;
    int cj = ord[j];
    double sc = tr(cid, cj) + 0.02 * fabs(G->inst.c[cid].ready - G->inst.c[cj].ready);
    if (sc < bestScore)
    {
      bestScore = sc;
      bestj = j;
    }
  }

  if (GARandomBit())
  {
    swap(ord[i], ord[bestj]);
  }
  else
  {
    int v = ord[i];
    ord.erase(ord.begin() + i);
    int pos = min(bestj, (int)ord.size());
    ord.insert(ord.begin() + pos, v);
  }
  setOrder(g, ord);
  return 1;
}

float objective(GAGenome &gg)
{
  auto &g = (GAStringGenome &)gg;
  Decoded d = decodeGenome(g);
  if (!d.feasible)
    return -1e20f;
  // maximize fitness equivalent to minimizing (routes first, then distance)
  double score = 1e7 - d.numRoutes * 1e5 - d.distance;
  return (float)score;
}

void orderedInit(GAGenome &gg)
{
  auto &g = (GAStringGenome &)gg;
  int n = g.size();
  vector<int> rem;
  rem.reserve(n);
  for (int i = 1; i <= n; ++i)
    rem.push_back(i);
  vector<int> ord;
  ord.reserve(n);
  int cur = 0;
  while (!rem.empty())
  {
    vector<pair<double, int>> cand;
    for (int cid : rem)
    {
      // bias toward near + early-window customers (paper-style prior knowledge)
      double score = tr(cur, cid) + 0.03 * G->inst.c[cid].ready;
      cand.push_back(make_pair(score, cid));
    }
    sort(cand.begin(), cand.end());
    int k = min(5, (int)cand.size());
    int pick = GARandomInt(0, k - 1);
    int nxt = cand[pick].second;
    ord.push_back(nxt);
    cur = nxt;
    rem.erase(find(rem.begin(), rem.end(), nxt));
  }
  for (int i = 0; i < n; ++i)
    g.gene(i, (char)ord[i]);
  for (int i = 0; i < n; ++i)
    if (GARandomBit())
      g.swap(i, GARandomInt(0, n - 1));
}

Decoded postImprove(const Decoded &in)
{
  Decoded best = in;
  // Intra-route 2-opt
  for (size_t ri = 0; ri < best.routes.size(); ++ri)
  {
    vector<int> r = best.routes[ri];
    bool improved = true;
    while (improved)
    {
      improved = false;
      double base = 0.0;
      if (!routeFeasible(r, base) || r.size() < 4)
        break;
      double bestd = base;
      vector<int> bestr = r;
      for (int i = 0; i + 2 < (int)r.size(); ++i)
      {
        for (int j = i + 2; j < (int)r.size(); ++j)
        {
          vector<int> nr = r;
          reverse(nr.begin() + i, nr.begin() + j + 1);
          double nd = 0.0;
          if (routeFeasible(nr, nd) && nd + 1e-9 < bestd)
          {
            bestd = nd;
            bestr = nr;
            improved = true;
          }
        }
      }
      r = bestr;
    }
    best.routes[ri] = r;
  }
  // Cross-route relocate from smallest route
  bool changed = true;
  while (changed)
  {
    changed = false;
    if (best.routes.size() < 2)
      break;
    int sidx = 0;
    for (int i = 1; i < (int)best.routes.size(); ++i)
      if (best.routes[i].size() < best.routes[sidx].size())
        sidx = i;
    vector<int> src = best.routes[sidx];
    for (int cid : src)
    {
      vector<int> src2 = src;
      src2.erase(find(src2.begin(), src2.end(), cid));
      for (int j = 0; j < (int)best.routes.size(); ++j)
      {
        if (j == sidx)
          continue;
        for (int p = 0; p <= (int)best.routes[j].size(); ++p)
        {
          vector<vector<int>> cand = best.routes;
          cand[sidx] = src2;
          cand[j].insert(cand[j].begin() + p, cid);
          if (cand[sidx].empty())
            cand.erase(cand.begin() + sidx);
          int nr = (int)cand.size();
          double nd = 0.0;
          bool ok = true;
          for (auto &rr : cand)
          {
            double rd = 0.0;
            if (!routeFeasible(rr, rd))
            {
              ok = false;
              break;
            }
            nd += rd;
          }
          if (ok && betterRD(nr, nd, best.numRoutes, best.distance))
          {
            best.routes = cand;
            best.numRoutes = nr;
            best.distance = nd;
            changed = true;
            goto next_round;
          }
        }
      }
    }
  next_round:;
  }

  // Cross-route 1-1 exchange (helps tighten mixed R/RC instances).
  changed = true;
  while (changed)
  {
    changed = false;
    int m = (int)best.routes.size();
    for (int a = 0; a < m; ++a)
    {
      for (int b = a + 1; b < m; ++b)
      {
        for (int ia = 0; ia < (int)best.routes[a].size(); ++ia)
        {
          for (int ib = 0; ib < (int)best.routes[b].size(); ++ib)
          {
            vector<vector<int>> cand = best.routes;
            swap(cand[a][ia], cand[b][ib]);
            double nd = 0.0;
            bool ok = true;
            for (auto &rr : cand)
            {
              double rd = 0.0;
              if (!routeFeasible(rr, rd))
              {
                ok = false;
                break;
              }
              nd += rd;
            }
            if (ok && betterRD((int)cand.size(), nd, best.numRoutes, best.distance))
            {
              best.routes = cand;
              best.numRoutes = (int)cand.size();
              best.distance = nd;
              changed = true;
              goto next_exchange_round;
            }
          }
        }
      }
    }
  next_exchange_round:;
  }

  // Global cross-route relocate (best-improvement across all route pairs).
  changed = true;
  while (changed)
  {
    changed = false;
    int bestFrom = -1, bestTo = -1, bestI = -1, bestP = -1;
    double bestND = best.distance;
    int m = (int)best.routes.size();
    for (int a = 0; a < m; ++a)
    {
      if (best.routes[a].empty())
        continue;
      for (int i = 0; i < (int)best.routes[a].size(); ++i)
      {
        int cid = best.routes[a][i];
        for (int b = 0; b < m; ++b)
        {
          if (a == b)
            continue;
          for (int p = 0; p <= (int)best.routes[b].size(); ++p)
          {
            vector<vector<int>> cand = best.routes;
            cand[a].erase(cand[a].begin() + i);
            int tb = b;
            if (cand[a].empty())
            {
              if (tb > a)
                tb--; // keep target index valid after erase
              cand.erase(cand.begin() + a);
            }
            if (tb < 0 || tb >= (int)cand.size())
              continue;
            cand[tb].insert(cand[tb].begin() + p, cid);
            int nr = (int)cand.size();
            double nd = 0.0;
            bool ok = true;
            for (auto &rr : cand)
            {
              double rd = 0.0;
              if (!routeFeasible(rr, rd))
              {
                ok = false;
                break;
              }
              nd += rd;
            }
            if (ok && betterRD(nr, nd, best.numRoutes, bestND))
            {
              bestFrom = a;
              bestTo = b;
              bestI = i;
              bestP = p;
              bestND = nd;
            }
          }
        }
      }
    }
    if (bestFrom >= 0)
    {
      vector<vector<int>> cand = best.routes;
      int cid = cand[bestFrom][bestI];
      cand[bestFrom].erase(cand[bestFrom].begin() + bestI);
      int to = bestTo;
      if (cand[bestFrom].empty())
      {
        if (to > bestFrom)
          to--;
        cand.erase(cand.begin() + bestFrom);
      }
      cand[to].insert(cand[to].begin() + bestP, cid);
      best.routes = cand;
      best.distance = bestND;
      best.numRoutes = (int)cand.size();
      changed = true;
    }
  }

  // Light 2-opt* between two routes: exchange suffixes.
  changed = true;
  while (changed)
  {
    changed = false;
    int m = (int)best.routes.size();
    for (int a = 0; a < m; ++a)
    {
      for (int b = a + 1; b < m; ++b)
      {
        const auto &ra = best.routes[a];
        const auto &rb = best.routes[b];
        if (ra.size() < 2 || rb.size() < 2)
          continue;
        for (int ia = 1; ia < (int)ra.size(); ++ia)
        {
          for (int ib = 1; ib < (int)rb.size(); ++ib)
          {
            vector<int> na, nb;
            na.insert(na.end(), ra.begin(), ra.begin() + ia);
            na.insert(na.end(), rb.begin() + ib, rb.end());
            nb.insert(nb.end(), rb.begin(), rb.begin() + ib);
            nb.insert(nb.end(), ra.begin() + ia, ra.end());

            double da = 0.0, db = 0.0;
            if (!routeFeasible(na, da) || !routeFeasible(nb, db))
              continue;

            vector<vector<int>> cand = best.routes;
            cand[a] = na;
            cand[b] = nb;
            double nd = 0.0;
            bool ok = true;
            for (auto &rr : cand)
            {
              double rd = 0.0;
              if (!routeFeasible(rr, rd))
              {
                ok = false;
                break;
              }
              nd += rd;
            }
            if (ok && betterRD((int)cand.size(), nd, best.numRoutes, best.distance))
            {
              best.routes = cand;
              best.distance = nd;
              best.numRoutes = (int)cand.size();
              changed = true;
              goto next_star_round;
            }
          }
        }
      }
    }
  next_star_round:;
  }
  // recompute
  best.numRoutes = (int)best.routes.size();
  best.distance = 0.0;
  for (auto &rr : best.routes)
  {
    double d = 0.0;
    if (!routeFeasible(rr, d))
    {
      best.feasible = false;
      return best;
    }
    best.distance += d;
  }
  best.feasible = true;
  return best;
}

Decoded postImproveIter(const Decoded &in, int rounds)
{
  Decoded cur = in;
  if (!cur.feasible)
    return cur;
  for (int i = 0; i < rounds; ++i)
  {
    Decoded nxt = postImprove(cur);
    if (!nxt.feasible)
      break;
    if (betterRD(nxt.numRoutes, nxt.distance, cur.numRoutes, cur.distance))
      cur = nxt;
    else
      break;
  }
  return cur;
}

void writeResult(const string &file, const Instance &inst, const Decoded &d, double sec)
{
  ofstream o(file);
  o << "Instance: " << inst.name << "\n";
  o << "Vehicles: " << d.numRoutes << "\n";
  o << "Distance: " << d.distance << "\n";
  o << "RuntimeSec: " << sec << "\n";
  o << "Routes:\n";
  for (size_t i = 0; i < d.routes.size(); ++i)
  {
    o << "  " << (i + 1) << ": 0";
    for (int x : d.routes[i])
      o << " " << x;
    o << " 0\n";
  }
}

int main(int argc, char **argv)
{
  vector<string> instances;
  string outdir = "output";
  // Strongest mode defaults.
  int runs = 1, seed = 42;
  // Tuned defaults for balanced speed + quality (paper-matching when --paper-match is used).
  int popSize = 85, generations = 500;
  bool intensive = true;
  bool paperMatch = false;
  bool fastMode = false;
  bool runAll = false;
  bool listOnly = false;

  auto fileExists = [](const string &p) -> bool
  {
    error_code ec;
    return filesystem::exists(filesystem::path(p), ec);
  };
  auto toLower = [](string s) -> string
  {
    for (char &ch : s)
      ch = (char)tolower((unsigned char)ch);
    return s;
  };
  auto resolveInstance = [&](const string &raw) -> string
  {
    if (fileExists(raw))
      return raw;
    string s = raw;
    if (s.find(".txt") == string::npos)
      s += ".txt";
    string p1 = "solomon/" + s;
    string p2 = "solomon\\" + s;
    if (fileExists(p1))
      return p1;
    if (fileExists(p2))
      return p2;
    return raw;
  };

  for (int i = 1; i < argc; ++i)
  {
    string a = argv[i];
    if (a == "--instances")
    {
      while (i + 1 < argc && string(argv[i + 1]).rfind("--", 0) != 0)
        instances.push_back(argv[++i]);
    }
    else if (a == "--test" && i + 1 < argc)
    {
      instances.push_back(argv[++i]);
    }
    else if (a == "--tests" && i + 1 < argc)
    {
      string s = argv[++i];
      string cur;
      for (size_t k = 0; k <= s.size(); ++k)
      {
        if (k == s.size() || s[k] == ',' || s[k] == ';')
        {
          if (!cur.empty())
            instances.push_back(cur);
          cur.clear();
        }
        else
          cur.push_back(s[k]);
      }
    }
    else if (a == "--all")
    {
      runAll = true;
    }
    else if (a == "--list")
    {
      listOnly = true;
    }
    else if (a == "--outdir" && i + 1 < argc)
      outdir = argv[++i];
    else if (a == "--runs" && i + 1 < argc)
      runs = stoi(argv[++i]);
    else if (a == "--seed" && i + 1 < argc)
      seed = stoi(argv[++i]);
    else if (a == "--pop-size" && i + 1 < argc)
      popSize = stoi(argv[++i]);
    else if (a == "--generations" && i + 1 < argc)
      generations = stoi(argv[++i]);
    else if (a == "--intensive")
      intensive = true;
    else if (a == "--quick")
      intensive = false;
    else if (a == "--fast")
      fastMode = true;
    else if (a == "--paper-match")
      paperMatch = true;
    else if (a.rfind("--", 0) != 0)
    {
      // Positional shorthand: r101 / rc101 / c101 / full path.
      instances.push_back(a);
    }
  }

  if (listOnly)
  {
    vector<string> names;
    for (auto &e : filesystem::directory_iterator("solomon"))
    {
      if (e.path().extension() == ".txt")
        names.push_back(e.path().stem().string());
    }
    sort(names.begin(), names.end());
    cout << "Available tests (" << names.size() << "):\n";
    for (auto &n : names)
      cout << "  " << n << "\n";
    return 0;
  }

  if (instances.empty() && !runAll)
  {
    if (toLower(DEFAULT_RUN_TARGET) == "all")
      runAll = true;
    else
      instances.push_back(DEFAULT_RUN_TARGET);
  }

  if (runAll)
  {
    instances.clear();
    for (auto &e : filesystem::directory_iterator("solomon"))
      if (e.path().extension() == ".txt")
        instances.push_back(e.path().string());
    sort(instances.begin(), instances.end());
  }
  else
  {
    for (string &s : instances)
      s = resolveInstance(s);
  }

  filesystem::create_directories(outdir);

  int totalInstances = instances.size();
  int currentInstance = 0;

  for (const auto &ip : instances)
  {
    currentInstance++;
    Instance inst = loadSolomon(ip);
    cout << "Running " << currentInstance << "/" << totalInstances << ": " << inst.name << endl;
    int runsEff = runs;
    int improveRounds = 2;
    int eliteTopK = 10;
    string nm = inst.name;
    for (char &ch : nm)
      ch = (char)toupper((unsigned char)ch);
    if (intensive)
    {
      if (nm.rfind("RC", 0) == 0)
      {
        popSize = max(popSize, 110);
        generations = max(generations, 600);
      }
      else if (nm.rfind("R", 0) == 0)
      {
        popSize = max(popSize, 100);
        generations = max(generations, 550);
      }
      else if (nm.rfind("C", 0) == 0)
      {
        popSize = max(popSize, 85);
        generations = max(generations, 500);
      }
      improveRounds = 4;
    }
    else
    {
      // Keep quick mode reasonably strong so 1-run quality stays close to paper.
      popSize = min(popSize, 60);
      generations = min(generations, 350);
      improveRounds = 2;
    }

    if (fastMode)
    {
      intensive = false;
      popSize = min(popSize, 50);
      generations = min(generations, 250);
      improveRounds = 1;
      runs = 1;
    }

    if (paperMatch)
    {
      // Keep behavior closer to the paper's baseline hybrid GA.
      if (nm.rfind("RC", 0) == 0)
      {
        eliteTopK = 10;
        improveRounds = 4;
        popSize = min(popSize, 90);
        generations = min(generations, 450);
      }
      else
      {
        eliteTopK = 3;
        improveRounds = min(improveRounds, 2);
        popSize = min(popSize, 70);
        generations = min(generations, 280);
      }
    }

    Ctx ctx;
    ctx.inst = inst;
    int nall = (int)inst.c.size();
    ctx.dist.assign(nall, vector<double>(nall, 0.0));
    for (int i = 0; i < nall; ++i)
      for (int j = 0; j < nall; ++j)
        ctx.dist[i][j] = hypot(inst.c[i].x - inst.c[j].x, inst.c[i].y - inst.c[j].y);
    G = &ctx;

    Decoded best;
    best.numRoutes = 1e9;
    best.distance = 1e18;
    int bestRun = -1;

    auto t0 = chrono::steady_clock::now();
    for (int r = 0; r < runsEff; ++r)
    {
      GARandomSeed(seed + r);
      GAStringAlleleSet alleles;
      int n = (int)inst.c.size() - 1;
      for (int i = 1; i <= n; ++i)
        alleles.add((char)i);

      GAStringGenome genome(n, alleles, objective);
      genome.initializer(orderedInit);
      genome.mutator(guidedMutator);

      GADemeGA ga(genome);
      if (fastMode)
        ga.nPopulations(1);
      else
        ga.nPopulations(2);
      ga.nMigration(fastMode ? 0 : 5);
      ga.populationSize(popSize);
      ga.nGenerations(generations);
      ga.pCrossover(0.85f);
      ga.pMutation(0.20f);
      ga.crossover(routeBasedCrossover);
      ga.selector(GARouletteWheelSelector());
      ga.maximize();
      ga.evolve();

      Decoded runBest;
      runBest.numRoutes = 1e9;
      runBest.distance = 1e18;
      for (int p = 0; p < ga.nPopulations(); ++p)
      {
        auto &pop = ga.population(p);
        int kTop = min(eliteTopK, pop.size());
        for (int i = 0; i < kTop; ++i)
        {
          GAStringGenome &gi = (GAStringGenome &)pop.individual(i);
          Decoded d = decodeGenome(gi);
          d = postImproveIter(d, paperMatch ? improveRounds : (improveRounds + 1));
          if (d.numRoutes < runBest.numRoutes || (d.numRoutes == runBest.numRoutes && d.distance < runBest.distance))
          {
            runBest = d;
          }
        }
      }

      runBest = postImproveIter(runBest, improveRounds);
      if (runBest.numRoutes < best.numRoutes || (runBest.numRoutes == best.numRoutes && runBest.distance < best.distance))
      {
        best = runBest;
        bestRun = r;
      }
    }
    auto t1 = chrono::steady_clock::now();
    double sec = chrono::duration<double>(t1 - t0).count();

    string stem = filesystem::path(ip).stem().string();
    string of = outdir + "/" + stem + ".txt";
    writeResult(of, inst, best, sec);
    cout << inst.name << " -> " << best.numRoutes << " / " << best.distance << "\n";
  }

  return 0;
}
