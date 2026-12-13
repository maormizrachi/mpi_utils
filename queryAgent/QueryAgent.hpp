#ifndef QUERY_AGENT_HPP
#define QUERY_AGENT_HPP


#include <algorithm>
#include <functional>
#include <utility>
#include <mpi.h>

#include "AnswerAgent.hpp"
#include "TalkAgent.hpp"
#include "QueryData.hpp"
#include <mpi_utils/BatchTrace.hpp>

template<typename QueryData, typename AnswerType>
class QueryAgent
{
public:
    QueryAgent(const TalkAgent<QueryData> *talkAgent, AnswerAgent<QueryData, AnswerType> *answerAgent, bool sendToSelf = false, const MPI_Comm &comm = MPI_COMM_WORLD);
    
    virtual ~QueryAgent() = default;

    virtual QueryBatchInfo<QueryData, AnswerType> runBatch(const std::vector<QueryData> &queries) = 0;
    
    virtual std::vector<std::vector<size_t>> &getRecvData() = 0;
    
    virtual std::vector<int> &getRecvProc() = 0;

    // Diagnostics only: while Trace is non-null, runBatch writes its per-rank counters and timers into it (reset at the
    // start of every batch). Agents without instrumentation ignore it.
    virtual void SetBatchTrace(QueryBatchTrace *Trace) {(void)Trace;}

    // Runs task(i) for i in [0, n), possibly on several threads
    using ParallelFor = std::function<void(size_t n, const std::function<void(size_t)> &task)>;

    // With a parallel loop, the queries of different ranks are answered at once, each rank's in order on one
    // thread (the answer agent's answers to different ranks must not depend on each other). Only this
    // thread calls MPI. None (the default): all on this thread.
    void setParallelFor(ParallelFor loop) { this->parallelFor = std::move(loop); }

protected:
    ParallelFor parallelFor;
    MPI_Comm comm;
    int rank, size;
    const TalkAgent<QueryData> *talkAgent; // answers to whom we should talk to, given a query
    AnswerAgent<QueryData, AnswerType> *answerAgent; // an answer agent
    bool sendToSelf; // should send queries to self

    // The answers to `queries` (each with the rank that sent it), each rank's in the order given (an answer may
    // depend on that rank's earlier ones): with a parallel loop and several ranks, one thread per rank
    std::vector<std::vector<AnswerType>> answerInRankOrder(const std::vector<std::pair<int, SubQueryData<QueryData>>> &queries);
};

template<typename QueryData, typename AnswerType>
QueryAgent<QueryData, AnswerType>::QueryAgent(const TalkAgent<QueryData> *talkAgent, AnswerAgent<QueryData, AnswerType> *answerAgent, bool sendToSelf, const MPI_Comm &comm)
{
    MPI_Comm_size(comm, &this->size);
    MPI_Comm_rank(comm, &this->rank);
    this->talkAgent = talkAgent;
    this->answerAgent = answerAgent;
    this->sendToSelf = sendToSelf;
    this->comm = comm;
}

template<typename QueryData, typename AnswerType>
std::vector<std::vector<AnswerType>> QueryAgent<QueryData, AnswerType>::answerInRankOrder(const std::vector<std::pair<int, SubQueryData<QueryData>>> &queries)
{
    std::vector<int> ranks;
    std::vector<std::vector<size_t>> queriesOfRank;
    for(size_t q = 0; q < queries.size(); ++q)
    {
        const int rank = queries[q].first;
        const size_t slot = std::find(ranks.begin(), ranks.end(), rank) - ranks.begin();
        if(slot == ranks.size())
        {
            ranks.push_back(rank);
            queriesOfRank.emplace_back();
        }
        queriesOfRank[slot].push_back(q);
    }
    std::vector<std::vector<AnswerType>> answers(queries.size());
    const auto answerQuery = [this, &queries, &answers](size_t q)
    {
        answers[q] = this->answerAgent->answer(queries[q].second.data, queries[q].first);
    };
    if(this->parallelFor and ranks.size() > 1)
    {
        this->answerAgent->beforeAnsweringRanks(ranks);
        this->parallelFor(ranks.size(), [&queriesOfRank, &answerQuery](size_t slot)
        {
            for(const size_t &q : queriesOfRank[slot])
            {
                answerQuery(q);
            }
        });
        std::vector<int> ranksGivenPoints;
        for(size_t q = 0; q < queries.size(); ++q)
        {
            const int rank = queries[q].first;
            if(not answers[q].empty() and std::find(ranksGivenPoints.begin(), ranksGivenPoints.end(), rank) == ranksGivenPoints.end())
            {
                ranksGivenPoints.push_back(rank);
            }
        }
        this->answerAgent->afterAnsweringRanks(ranksGivenPoints);
    }
    else
    {
        for(size_t q = 0; q < queries.size(); ++q)
        {
            answerQuery(q);
        }
    }
    return answers;
}


#endif // QUERY_AGENT_HPP