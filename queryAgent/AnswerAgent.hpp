#ifndef _ANSWER_AGENT_HPP
#define _ANSWER_AGENT_HPP

#include <vector>

template<typename QueryData, typename AnswerType>
class AnswerAgent
{
public:
    virtual ~AnswerAgent() = default;
    
    virtual std::vector<AnswerType> answer(const QueryData &query, int _rank) = 0;

    // When the queries of several ranks are answered at once (see QueryAgent::setParallelFor), each rank's
    // in order on one thread: before, on this thread, the ranks about to be answered; after, the ranks
    // given points, in the order of their first answer with points
    virtual void beforeAnsweringRanks(const std::vector<int> &) {}
    virtual void afterAnsweringRanks(const std::vector<int> &) {}
};

#endif // _ANSWER_AGENT_HPP