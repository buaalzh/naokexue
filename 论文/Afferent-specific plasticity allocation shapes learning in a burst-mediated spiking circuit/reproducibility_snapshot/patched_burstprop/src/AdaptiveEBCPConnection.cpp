#include "AdaptiveEBCPConnection.h"
#include "polarity_kernel_593378.h"

using namespace auryn;

AdaptiveEBCPConnection::AdaptiveEBCPConnection(
                             SpikingGroup * source,
                             NeuronGroup * destination,
                             AurynWeight weight,
                             AurynFloat sparseness,
                             AurynFloat eta,
                             AurynFloat maxweight,
                             AurynFloat tau_pre,
                             TransmitterType transmitter,
                               std::string name)
: EBCPConnection(source, destination, weight, sparseness, eta, maxweight, tau_pre, transmitter, name)
{
    if ( !name.empty() )
        set_name("AdaptiveEBCPConnection");
    // homeostasis constants (min and max event rate)
    min_rate = 2.;
    max_rate = 12.;
    
    // auxiliary postsyn event trace
    tr_event_aux = new EulerTrace(src->get_vector_size(), tr_event->get_tau());

}

AdaptiveEBCPConnection::AdaptiveEBCPConnection(SpikingGroup * source,
                                               NeuronGroup * destination,
                                               TransmitterType transmitter,
                                               AurynFloat eta,
                                               AurynFloat maxweight,
                                               AurynFloat tau_pre)
: EBCPConnection(source, destination, transmitter, eta, maxweight, tau_pre)
{
    // homeostasis constants (min and max event rate)
    min_rate = 2.;
    max_rate = 12.;
    
    // auxiliary postsyn event trace
    tr_event_aux = new EulerTrace(src->get_vector_size(), tr_event->get_tau());
}

AdaptiveEBCPConnection::AdaptiveEBCPConnection(SpikingGroup * source,
                                               NeuronGroup * destination,
                                               TransmitterType transmitter)
: EBCPConnection(source, destination, transmitter)
{
}


void AdaptiveEBCPConnection::finalize() {
    EBCPConnection::finalize();
}

void AdaptiveEBCPConnection::free()
{
    delete tr_event_aux;
}

AdaptiveEBCPConnection::~AdaptiveEBCPConnection()
{
    if ( dst->get_post_size() > 0 )
        free();
}


AurynWeight AdaptiveEBCPConnection::on_pre(NeuronID post)
{
    const NeuronID ts = dst->global2rank(post); // only to be used for post traces
    // compute hom part of local error signal
    double hom = 0.0;
    const double rate = tr_event->normalized_get(ts);
    if (rate<min_rate) {
        hom = (min_rate-rate);
        // std::cout << "hom event" << std::endl;
    }

    AurynDouble dw = eta_*hom;
    return dw;
}

void AdaptiveEBCPConnection::propagate_backward(const NeuronID translated_post, const AurynState valence)
{
    if (stdp_active) {
        // compute hom part of local error signal
        double hom_neg = 0.0;
        const double estimated_event_rate = tr_event->normalized_get(translated_post);
        if (estimated_event_rate>max_rate) {
            // std::cout << "hom dep" << std::endl;
            hom_neg = -(estimated_event_rate - max_rate)/estimated_event_rate;
        }
        const NeuronID post = dst->rank2global(translated_post);
        if(signed_polarity593378==-1) ++signed_flip_calls593378;
        
        std::vector<double> tonic_values;
        std::size_t tonic_index = 0;
        const bool extra_active = tonic_event_ && tonic_mode_ != 0 && tonic_delta_ != 0.;
        if (extra_active) {
            AdaptiveEBCPConnection* first = tonic_second_ ? tonic_peer_ : this;
            AdaptiveEBCPConnection* second = tonic_second_ ? this : tonic_peer_;
            for (const NeuronID* edge=first->bkw->get_row_begin(post); edge!=first->bkw->get_row_end(post); ++edge)
                tonic_values.push_back(first->eta_*first->tonic_cache_.at(*edge));
            if (tonic_second_) tonic_index=tonic_values.size();
            for (const NeuronID* edge=second->bkw->get_row_begin(post); edge!=second->bkw->get_row_end(post); ++edge)
                tonic_values.push_back(second->eta_*second->tonic_cache_.at(*edge));
        }
        // loop over all presynaptic partners
        for (const NeuronID * c = bkw->get_row_begin(post) ; c != bkw->get_row_end(post) ; ++c ) {
            // computes plasticity update
            AurynWeight * weight = bkw->get_data(c);
            
            const NeuronID pre = *c;
            *weight += eta_*polarity_valence593378(valence,hom_neg,signed_polarity593378)*tr_event_pre->get(pre);
            if (extra_active) {
                const double added = tonic_extra_593330(tonic_values, tonic_index++, tonic_mode_, tonic_delta_, true, true);
                *weight += added;
                ++tonic_count_; tonic_mass_ += added;
                tonic_clips_ += (*weight > get_max_weight() || *weight < get_min_weight());
            }
            // clips weights
            if ( *weight > get_max_weight() ) *weight = get_max_weight();
            else
                if ( *weight < get_min_weight() ) *weight = get_min_weight();
        }
    }
}

void AdaptiveEBCPConnection::compute_burst_rate()
{
    // loop over all spikes to separate events from bursts
    SpikeContainer::const_iterator spk;
    for ( spk = dst->get_spikes_immediate()->begin() ;
         spk < dst->get_spikes_immediate()->end() ;
         ++spk ) {
        const NeuronID s = dst->global2rank(*spk);
        
        // detect first spike in bursts and non-burst spikes
        if ( tr_post->get(s) < burst_thr ) {
            
            tr_event_aux->set(s, tr_event->get(s));
            burst_state->set(s,0);
            AurynFloat BP_estimate = tr_burst->normalized_get(s)/tr_event->normalized_get(s);
            tonic_event_ = true;
            if (BP_estimate < 1.)
            {
                propagate_backward(s, -BP_estimate);
            }
            else propagate_backward(s, -1.);
            tonic_event_ = false;
            // it is preferable to update tr_event after propagate backward
            tr_event->inc(s);
        }
        
        // detect second spike in burst
        if ( tr_post->get(s) > burst_thr && burst_state->get(s) == 0 ) {
            tr_burst->inc(s);
            burst_state->set(s,1);
            //propagate_backward(s, tr_event_aux->get(s)*exp(10e-3/tr_event->get_tau())/tr_event_aux->get_tau()); //DEBUG
            propagate_backward(s, 1);
            
        }
    }
}

void AdaptiveEBCPConnection::propagate()
{
    compute_presyn_event_rate();
    compute_burst_rate();
}

void AdaptiveEBCPConnection::evolve()
{
    tr_event->evolve();
    tr_burst->evolve();
    tr_event_pre->evolve();
    tr_event_aux->evolve();
    if (tonic_mode_ != 0) {
        for (std::size_t j=0;j<tonic_cache_.size();++j) tonic_cache_[j]=tr_event_pre->get(j);
    }
}

void AdaptiveEBCPConnection::set_post_trace_event_tau(AurynFloat x){
    tr_event->set_timeconstant(x);
}

void AdaptiveEBCPConnection::set_post_trace_burst_tau(AurynFloat x){
    tr_burst->set_timeconstant(x);
}

