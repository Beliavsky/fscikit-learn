program test_impute_search
 use sklearn_common,only:dp,require
 use sklearn_simple_impute,only:simple_imputer
 use sklearn_knn_impute,only:knn_imputer
 use sklearn_missing_indicator,only:missing_indicator
 use sklearn_impute_search,only:reset_imputer_fit,set_imputer_parameter
 use sklearn_feature_composition,only:reset_composition_fit
 use sklearn_feature_extraction,only:feature_string
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:param,parameter_set
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(simple_imputer)::simple
 type(knn_imputer)::knn
 type(missing_indicator)::indicator
 type(feature_string)::input(3),bad(3)
 type(feature_string),allocatable::names(:)
 type(parameter_set)::settings
 class(*),allocatable::copy
 real(dp)::x(4,3),nan
 real(dp),allocatable::z(:,:)
 logical::handled
 character(32)::arg
 call get_command_argument(1,arg)
 nan=ieee_value(0._dp,ieee_quiet_nan)
 input=[feature_string('height'),feature_string('weight'),feature_string('empty')];bad=input;bad(1)%text='wrong'
 x(1,:)=[1._dp,nan,nan];x(2,:)=[2._dp,4._dp,nan];x(3,:)=[3._dp,6._dp,nan];x(4,:)=[4._dp,8._dp,nan]
 if(arg=='unfitted_names')then
  names=knn%get_feature_names_out();error stop 'unfitted names accepted'
 end if
 knn%add_indicator=.true.;knn%keep_empty_features=.true.;knn%n_neighbors=2
 z=knn%fit_transform(x,feature_names=input);names=knn%get_feature_names_out()
 call require(size(z,2)==5.and.size(names)==4,'Source retained-empty KNN names omit empty fit columns')
 call require(names(1)%text=='height'.and.names(3)%text=='missingindicator_weight','KNN learned names and indicators')
 if(arg=='wrong_names')then
  names=knn%get_feature_names_out(bad);error stop 'wrong learned names accepted'
 else if(arg=='name_count')then
  names=knn%get_feature_names_out(input(:2));error stop 'wrong name count accepted'
 else if(arg=='unknown')then
  call set_imputer_parameter(knn,'neighbors_typo',param(2),handled);error stop 'unknown parameter accepted'
 else if(arg=='long_metric')then
  call set_imputer_parameter(knn,'metric',param('nan_euclidean_extra_suffix'),handled);error stop 'truncated metric accepted'
 end if
 allocate(copy,source=knn);call reset_composition_fit(copy,handled)
 select type(copy)
 type is(knn_imputer)
  call require(copy%n_features_in_==0.and..not.allocated(copy%valid_mask_).and..not.allocated(copy%feature_names_in_),'composition KNN clone drops learned state')
  call require(copy%n_neighbors==2.and.copy%add_indicator.and.copy%keep_empty_features,'KNN clone retains constructor')
 end select
 call reset_search_clone(knn)
 call require(.not.allocated(knn%indicator_%features_),'KNN search clone resets nested indicator')
 call knn%fit(x);names=knn%get_feature_names_out();call require(names(1)%text=='x0','unnamed refit clears names')
 call simple%fit(x,input);simple%strategy='callable';simple%statistic=>statistic
 call reset_search_clone(simple)
 call require(.not.allocated(simple%statistics_).and..not.allocated(simple%feature_names_in_),'simple clone clears statistics/names')
 call require(associated(simple%statistic,statistic),'simple clone preserves statistic callback')
 call indicator%fit(x);indicator%features='all';indicator%error_on_new=.false.
 call reset_search_clone(indicator)
 call require(indicator%features=='all'.and..not.indicator%error_on_new.and..not.allocated(indicator%features_),'indicator constructor clone')
 allocate(settings%items(6))
 settings%items(1)%name='n_neighbors';settings%items(1)%value=param(3)
 settings%items(2)%name='weights';settings%items(2)%value=param('distance')
 settings%items(3)%name='metric';settings%items(3)%value=param('nan_euclidean')
 settings%items(4)%name='missing_values';settings%items(4)%value=param(-9._dp)
 settings%items(5)%name='add_indicator';settings%items(5)%value=param(.false.)
 settings%items(6)%name='keep_empty_features';settings%items(6)%value=param(.false.)
 call set_search_params(knn,settings)
 call require(knn%n_neighbors==3.and.knn%weights=='distance'.and.knn%missing_values==-9,'KNN typed controls')
 call set_imputer_parameter(simple,'fill_value',param(),handled)
 call require(handled.and.simple%fill_value==0,'numeric default fill None')
 print *,'imputer constructor clones, typed controls and KNN names passed'
contains
 function statistic(values)result(value)
  real(dp),intent(in)::values(:)
  real(dp)::value
  value=sum(values)
 end function
end program
