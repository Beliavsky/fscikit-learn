program test_typed_cluster_information
 use sklearn_common,only:dp,require
 use sklearn_metrics,only:normalized_mutual_info_score,adjusted_mutual_info_score, &
  homogeneity_completeness_v_measure,homogeneity_score,completeness_score,v_measure_score
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_exceptions
 implicit none
 integer(int64)::truth(4)
 real(real32)::prediction(4)=[0._real32,.5_real32,0._real32,.5_real32]
 type(feature_string)::words(4)
 real(dp)::h,c,v,value
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 truth=[huge(1_int64),huge(1_int64),huge(1_int64)-1,huge(1_int64)-1]
 words(1)%text='a';words(2)%text='a';words(3)%text='b';words(4)%text='b'
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 value=normalized_mutual_info_score(truth,words)
 call require(abs(value-1)<1.e-15_dp,'NMI exact int64 and variable strings')
 value=adjusted_mutual_info_score(truth,prediction)
 call require(abs(value+.5_dp)<1.e-13_dp,'AMI mixed int64 and fractional real32 labels')
 call homogeneity_completeness_v_measure(truth,words,h,c,v,beta=2._dp)
 call require(abs(h-1)<1.e-15_dp.and.abs(c-1)<1.e-15_dp.and.abs(v-1)<1.e-15_dp,'typed HCV combined scores')
 call require(homogeneity_score(truth,prediction)==0.and.completeness_score(truth,prediction)==0,'typed H/C wrappers')
 call require(v_measure_score(truth,prediction,beta=0._dp)==0,'zero-beta independent typed partitions')
 value=adjusted_mutual_info_score([character(1)::],[integer(int64)::])
 call require(value==1,'typed empty AMI convention')
 call homogeneity_completeness_v_measure([character(1)::],[logical::],h,c,v)
 call require(h==1.and.c==1.and.v==1,'typed empty HCV convention')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'typed MI/HCV preserve IEEE state')
 print *,'Typed NMI/AMI/HCV, scalar wrappers, exact int64 identities, empty partitions and IEEE state: PASS'
end program
